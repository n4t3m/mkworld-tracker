"""Verify cached boundaries against the original video and render review sheets."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from mktracker.capture.video_source import VideoCapture
from mktracker.detection.race_finish import RaceFinishDetector
from mktracker.detection.race_results import RaceResultDetector
from mktracker.video_analysis import has_result_table, read_course
from mktracker.video_timeline import VideoTimeline, timestamp

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--expected-races", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-ui", action="store_true")
    parser.add_argument("--scan-hud", action="store_true",
                        help="Finish the Video Review HUD scan before checking playback")
    args = parser.parse_args()
    capture = VideoCapture()
    assert capture.open_file(args.source)
    timeline = VideoTimeline.load(args.source, capture.duration)
    assert timeline.complete, "Analysis is incomplete"
    assert len(timeline.races) == args.expected_races
    args.output.mkdir(parents=True, exist_ok=True)
    finish_detector = RaceFinishDetector()
    result_detector = RaceResultDetector()
    rows = []
    report = []
    previous_finish = -1
    for number, race in enumerate(timeline.races, 1):
        assert race.finish is not None and previous_finish < race.start < race.finish
        previous_finish = race.finish
        tiles = []
        checks = {"race": number, "course": race.track}
        for kind, seconds in [("preview", race.start), ("finish", race.finish), ("results", race.results)]:
            assert seconds is not None, f"Race {number}: missing {kind}"
            capture.seek(seconds)
            frame = capture.read_frame()
            assert frame is not None
            normalized = cv2.resize(frame, (1920, 1080))
            if kind == "preview":
                observed = read_course(normalized)
                assert observed == race.track, (number, observed, race.track)
            elif kind == "finish":
                assert finish_detector.is_active(normalized), f"Race {number}: finish not visible"
            else:
                assert (has_result_table(normalized) or result_detector.has_race_results(normalized)), (
                    f"Race {number}: results table not visible")
            checks[kind] = seconds
            tile = cv2.resize(frame, (640, 360))
            cv2.rectangle(tile, (0, 328), (640, 360), (0, 0, 0), -1)
            cv2.putText(tile, f"{number}: {kind} {timestamp(seconds)}", (8, 350), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
        report.append(checks)
        print(checks, flush=True)
    capture.close()
    for start in range(0, len(rows), 4):
        cv2.imwrite(str(args.output / f"races-{start+1:02d}-{min(start+4,len(rows)):02d}.jpg"), np.vstack(rows[start:start+4]))
    (args.output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified {len(report)} races against the original video.", flush=True)

    if args.scan_hud:
        from mktracker.detection.hit_events import HIT_SCAN_VERSION
        from mktracker.hit_scan import scan_hit_events
        if timeline.hit_scan_version != HIT_SCAN_VERSION:
            def show_scan_progress(current):
                if int(current.hit_scanned_until) % 60 == 0 or current.hit_scanned_until == current.duration:
                    print(f"HUD scan through {timestamp(current.hit_scanned_until)}", flush=True)

            assert scan_hit_events(timeline, progress=show_scan_progress), "HUD scan did not complete"
        assert timeline.hit_scanned_until >= timeline.duration
        print(f"Verified HUD scan completion: {len(timeline.lap_markers)} laps, "
              f"{len(timeline.hit_events)} hit cues, {len(timeline.item_events)} item cues, "
              f"{len(timeline.item_spin_intervals)} roulette intervals, "
              f"{len(timeline.item_held_intervals)} held-item intervals.")

    if args.check_ui:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt, QEventLoop, QTimer
        from PySide6.QtGui import QFont, QFontDatabase
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        from mktracker.ui.main_window import MainWindow
        # Validate the saved cache without starting another background scan.
        MainWindow._start_video_analysis = lambda *args, **kwargs: None
        app = QApplication([])
        if Path("C:/Windows/Fonts/segoeui.ttf").exists():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
            app.setFont(QFont("Segoe UI", 10))
        window = MainWindow(initial_video=args.source)
        window.show()
        app.processEvents()
        try:
            assert window._review_mode_combo.currentText() == "Custom Room"
            assert window._timeline.complete

            def check_race_names(index):
                assert window._selected_video_race == index
                race = timeline.races[index]
                if not race.placements:
                    return
                actual = [window._names_list.item(row).text()
                          for row in range(window._names_list.count())]
                expected = []
                for rank, name in race.placements:
                    evidence = race.placement_evidence.get(str(rank))
                    suffix = " [review]" if evidence and evidence.get("status") != "confirmed" else ""
                    expected.append(f"{rank}. {name}{suffix}")
                assert actual == expected, f"Race {index + 1}: displayed placements differ from the cache"

            starts = {}
            finish_count = 0
            for i in range(window._timeline_list.count()):
                item = window._timeline_list.item(i)
                kind = item.data(Qt.ItemDataRole.UserRole + 2)
                race_index = item.data(Qt.ItemDataRole.UserRole + 1)
                if kind == "race" and race_index is not None:
                    starts[race_index] = item.data(Qt.ItemDataRole.UserRole)
                elif kind == "finish":
                    finish_count += 1
            assert finish_count == len(report)
            assert starts == {i: race.start for i, race in enumerate(timeline.races)}
            window._seek_video(timeline.races[0].start)
            start_position = window._capture.position
            QTest.mouseClick(window._play_btn, Qt.MouseButton.LeftButton)
            playback_wait = QEventLoop()
            QTimer.singleShot(800, playback_wait.quit)
            playback_wait.exec()
            assert window._capture.position > start_position + .1, "Playback did not advance"
            for i in range(window._timeline_list.count()):
                item = window._timeline_list.item(i)
                window._timeline_list.scrollToItem(item)
                app.processEvents()
                QTest.mouseClick(window._timeline_list.viewport(), Qt.MouseButton.LeftButton,
                                 pos=window._timeline_list.visualItemRect(item).center())
                target = item.data(Qt.ItemDataRole.UserRole)
                if item.data(Qt.ItemDataRole.UserRole + 2) == "fall":
                    target = max(0, target - .5)
                assert abs(window._capture.position - target) <= .1
                assert window._paused
                race_index = item.data(Qt.ItemDataRole.UserRole + 1)
                if race_index is not None:
                    check_race_names(race_index)
            for index in dict.fromkeys((len(timeline.races) - 1, 0)):
                target = timeline.races[index].finish
                window._seek_slider.setValue(round(target * 1000))
                window._seek_from_slider()
                assert abs(window._capture.position - target) <= .1
                check_race_names(index)
            window._timeline_list.scrollToTop()
            app.processEvents()
            window.grab().save(str(args.output / "review-window.png"))
            print(f"Clicked and verified all {window._timeline_list.count()} GUI timeline entries.")
        finally:
            window.close()


if __name__ == "__main__":
    main()
