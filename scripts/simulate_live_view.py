"""Replay a recording through Live View's real state machine, without delivery.

This accelerated logical-clock replay preserves the 0.5/0.1-second detection cadence
used by the live UI across recording frame rates. It measures inference latency but does not reproduce
capture-driver buffering or guarantee real-time throughput. Detectors and OCR
are unmodified. Output is isolated; Discord and Gemini network calls are blocked.
"""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import json
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from mktracker.frame_geometry import game_frame
import mktracker.state_machine as live
import mktracker.detection.track_select as track_module
from mktracker.detection.match_settings import MatchSettings


class VideoClock:
    seconds = 0.

    def monotonic(self):
        return self.seconds

    def time(self):
        return time.time()


def main(*, capture_webhook=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manual-start-if-needed", action="store_true")
    parser.add_argument("--expect-rules", type=Path,
                        help="Check automatic startup against a JSON object of all six rules or null; stop after the probe")
    parser.add_argument("--scan-without-rules", action="store_true",
                        help="Keep looking for a rules screen through the end of the recording")
    parser.add_argument("--probe-seconds", type=float, default=75.)
    parser.add_argument("--start-seconds", type=float, default=0.)
    parser.add_argument("--limit-seconds", type=float, help="Stop at this timestamp in the recording")
    parser.add_argument("--expected-races", type=int, default=12)
    parser.add_argument("--worker-timeout-seconds", type=float, default=600.)
    args = parser.parse_args()
    if args.expect_rules is not None:
        if args.manual_start_if_needed or args.scan_without_rules:
            parser.error("--expect-rules uses only the automatic-start probe")
        try:
            expected_rules = json.loads(args.expect_rules.read_text(encoding="utf-8-sig"))
            if expected_rules is not None:
                fields = dataclasses.fields(MatchSettings)
                if not isinstance(expected_rules, dict) or expected_rules.keys() != {f.name for f in fields}:
                    raise ValueError("Expected all six MatchSettings fields or null")
                if any(type(expected_rules[f.name]) is not (int if f.name == "race_count" else str)
                       for f in fields):
                    raise ValueError("Use an integer race_count and strings for the other rules")
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if not live.NameModelReader.available():
            parser.error("Configure the local dark OCR checkpoint before checking rules")
    args.source, args.output = args.source.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(args.output / "live.log", encoding="utf-8")])
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Recording frame rate is unavailable")
    duration = total / fps
    first_frame = round(args.start_seconds * fps)
    stop_frame = min(total, round(args.limit_seconds * fps)) if args.limit_seconds is not None else total
    if (not 0 <= first_frame < stop_frame <= total or args.probe_seconds < 0
            or args.worker_timeout_seconds <= 0):
        parser.error("Choose a valid replay interval, nonnegative probe duration and positive worker timeout")
    clock = VideoClock()
    clock.seconds = first_frame / fps
    live.time = clock
    track_module.time = clock
    live._MATCHES_DIR = args.output / "matches"
    live._DEBUG_FINISH_DIR = args.output / "debug_finish"
    live._DEBUG_RANK_DIR = args.output / "debug_rank"
    live.load_debug_mode = lambda: False
    live.load_api_key = lambda: ""
    live.load_webhook_url = (lambda: "capture-only") if capture_webhook is not None else (lambda: "")
    if capture_webhook is not None:
        live.load_event_enabled = lambda _event: True
    fallback_requests = []
    errors = []
    jobs = []
    events = []
    latencies = []
    event_file = (args.output / "events.jsonl").open("w", encoding="utf-8")

    def blocked_send(*_args, **_kwargs):
        raise AssertionError("External message delivery is forbidden in a simulation")

    def blocked_rank(frame, race, callback, **kwargs):
        fallback_requests.append({"seconds": clock.seconds, "kind": "rank", "race": race})
        callback(None)

    def blocked_results(frames, race, callback, **kwargs):
        fallback_requests.append({"seconds": clock.seconds, "kind": "race_results", "race": race})
        callback(None, [])

    def blocked_final(frame, callback, **kwargs):
        fallback_requests.append({"seconds": clock.seconds, "kind": "match_results"})
        callback(None, [])

    live.send_message = capture_webhook if capture_webhook is not None else blocked_send
    live.request_race_rank = blocked_rank
    live.request_race_results = blocked_results
    live.request_match_results = blocked_final

    def tracked_thread(*positional, **kwargs):
        if positional:
            raise ValueError("Unexpected positional Thread construction")
        target = kwargs.pop("target")
        arguments = kwargs.pop("args", ())
        target_kwargs = kwargs.pop("kwargs", {})

        def invoke():
            try:
                target(*arguments, **target_kwargs)
            except Exception as error:
                errors.append({"seconds": clock.seconds, "worker": str(target), "error": repr(error)})
                logging.exception("Simulation worker failed")

        thread = threading.Thread(target=invoke, **kwargs)
        jobs.append(thread)
        return thread

    live.threading = SimpleNamespace(Thread=tracked_thread, Lock=threading.Lock)

    class TracedMachine(live.GameStateMachine):
        def _transition(self, state):
            previous = self.state
            super()._transition(state)
            event = {"seconds": round(clock.seconds, 4), "from": previous.name,
                     "to": state.name, "race": len(self.races),
                     "track": self.races[-1].track_name if self.races else None}
            events.append(event)
            event_file.write(json.dumps(event, ensure_ascii=False) + "\n")
            event_file.flush()
            print(json.dumps(event), flush=True)

    machine = TracedMachine()
    started = time.monotonic()
    updates = 0
    last_slot = 0

    def deliver(index, *, phase):
        nonlocal updates, last_slot
        clock.seconds = index / fps
        interval = (3 if machine.state in (live.GameState.WAITING_FOR_RACE_END,
                    live.GameState.DETECTING_RACE_RANK, live.GameState.READING_RACE_RESULTS) else 15)
        slot = int((index - first_frame + 1) * 30 / fps + 1e-7)
        previous_slot = last_slot
        last_slot = slot
        if slot // interval == previous_slot // interval:
            return
        ok, frame = cap.retrieve()
        if not ok:
            raise RuntimeError(f"Decode failure at {clock.seconds:.3f}s")
        before = time.monotonic()
        state = machine.state.name
        machine.update(game_frame(frame))
        latencies.append({"seconds": clock.seconds, "state": state, "phase": phase,
                          "wall_seconds": time.monotonic() - before, "interval": interval / 30})
        updates += 1

    probe_end = min(stop_frame, first_frame + round(args.probe_seconds * fps))
    if first_frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame):
        raise RuntimeError("Could not seek to the requested start frame")
    for index in range(first_frame, probe_end):
        if not cap.grab():
            raise RuntimeError("Recording ended during automatic-start probe")
        deliver(index, phase="automatic_probe")
        if machine.match_settings is not None:
            break
    automatic = {"sampled_through_seconds": clock.seconds,
                 "settings_detected": dataclasses.asdict(machine.match_settings) if machine.match_settings else None,
                 "state": machine.state.name}
    if args.expect_rules is not None:
        assert machine._name_model is not None
        ocr_failed = machine._name_model.disabled
        observed = automatic["settings_detected"]
        passed = updates > 0 and observed == expected_rules and not ocr_failed
        report = {"source": str(args.source), "passed": passed, "ocr_failed": ocr_failed,
                  "expected_rules": expected_rules, "replayed_from_seconds": first_frame / fps,
                  "automatic_probe": automatic, "updates": updates}
        (args.output / "rules.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        cap.release()
        event_file.close()
        machine.close()
        print(json.dumps(report), flush=True)
        raise SystemExit(0 if passed else 1)
    bootstrap = "automatic"
    if machine.match_settings is None and args.scan_without_rules and not args.manual_start_if_needed:
        bootstrap = "no rules in initial probe; continued automatic detection"
        first_index = probe_end
    elif machine.match_settings is None:
        if not args.manual_start_if_needed:
            raise RuntimeError("No rules screen detected; rerun with --manual-start-if-needed to test the remaining live flow")
        bootstrap = "manual: no rules screen detected at the start of the replay"
        machine.reset()
        clock.seconds = first_frame / fps
        # Only teams/race count are used to route this replay. Other fields
        # are explicit UI defaults, not claimed to have been read from video.
        machine.match_settings = MatchSettings("150cc", "Two Teams", "Normal", "No COM",
                                               args.expected_races, "10 seconds")
        machine.start_manual_match()
        machine.advance()
        last_slot = 0
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame):
            raise RuntimeError("Could not seek back to the start of the replay")
        first_index = first_frame
    else:
        first_index = index + 1
    (args.output / "bootstrap.json").write_text(json.dumps({"automatic_probe": automatic,
                  "bootstrap": bootstrap, "manual_defaults_are_not_verified_rules": bootstrap.startswith("manual:")}, indent=2))
    last_progress = -60.
    try:
        for index in range(first_index, stop_frame):
            if not cap.grab():
                raise RuntimeError(f"Unexpected end at {index / fps:.3f}s")
            deliver(index, phase="live_replay")
            if clock.seconds - last_progress >= 60:
                last_progress = clock.seconds
                progress = {"video_seconds": round(clock.seconds, 2), "duration": duration,
                            "wall_seconds": round(time.monotonic() - started, 2),
                            "state": machine.state.name, "races": len(machine.races),
                            "placements": [len(r.placements) for r in machine.races], "updates": updates}
                (args.output / "progress.json").write_text(json.dumps(progress, indent=2))
                print(json.dumps(progress), flush=True)
        deadline = time.monotonic() + args.worker_timeout_seconds
        next_worker_update = time.monotonic()
        while any(thread.is_alive() for thread in jobs) and time.monotonic() < deadline:
            if time.monotonic() >= next_worker_update:
                print(json.dumps({"waiting_for_workers": [job.name for job in jobs if job.is_alive()]}),
                      flush=True)
                next_worker_update = time.monotonic() + 30
            time.sleep(.1)
        pending = [thread.name for thread in jobs if thread.is_alive()]
        records = [str(path) for path in sorted(live._MATCHES_DIR.glob("*/match.json"))]
        durations = np.array([item["wall_seconds"] for item in latencies])
        summary = {"source": str(args.source), "duration_seconds": duration,
                   "replayed_from_seconds": first_frame / fps,
                   "replayed_through_seconds": clock.seconds, "bootstrap": bootstrap,
                   "automatic_probe": automatic, "state": machine.state.name,
                   "settings": dataclasses.asdict(machine.match_settings) if machine.match_settings else None,
                   "races": [dataclasses.asdict(race) for race in machine.races],
                   "final_results": machine.match_final_results,
                   "match_records": records, "fallback_requests_blocked": fallback_requests,
                   "worker_errors": errors, "pending_workers": pending,
                   "wall_seconds": time.monotonic() - started, "updates": updates,
                   "inference_latency_seconds": {"median": float(np.median(durations)),
                       "p95": float(np.quantile(durations, .95)), "max": float(durations.max()),
                       "updates_over_nominal_interval": sum(r["wall_seconds"] > r["interval"] for r in latencies)}
                       if len(durations) else None,
                   "scope": ("Actual live detectors/state machine, VOD clock, nominal live sampling. "
                             + ("Webhook payloads captured locally. " if capture_webhook is not None else "")
                             + "No Discord/Gemini delivery. Capture hardware/UI scheduling latency is not reproduced.")}
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.output / "latencies.json").write_text(json.dumps(latencies), encoding="utf-8")
        print(json.dumps({"finished": True, "races": len(machine.races), "records": records,
                          "worker_errors": errors, "pending_workers": pending}), flush=True)
    finally:
        cap.release()
        event_file.close()
        if not any(thread.is_alive() for thread in jobs):
            machine.close()


if __name__ == "__main__":
    main()
