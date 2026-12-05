from __future__ import annotations

import logging
import copy
import time
from bisect import bisect_right
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, QSize
from PySide6.QtGui import QFont, QFontDatabase, QImage, QPixmap
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QProgressBar,
    QSizePolicy,
    QSpinBox,
    QSlider,
    QStatusBar,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from mktracker.capture.video_source import VideoCapture, enumerate_sources
from mktracker.capture.live_reader import LiveFrameReader
from mktracker.review_playback import ReviewPlaybackRunner
from mktracker.live_tracking import LiveTrackingRunner
from mktracker.debug_config import load_debug_mode, save_debug_mode
from mktracker.detection.match_settings import MatchSettings
from mktracker.detection.name_model import needs_ocr_bundle, ocr_runtime_configured
from mktracker.detection.hud_position import HudPositionReader
from mktracker.detection.hud_coins import HudCoinReader
from mktracker.detection.hud_laps import HudLapReader
from mktracker.detection.hud_items import HudItemReader, ITEM_NAMES
from mktracker.detection.hit_events import HIT_SCAN_VERSION
from mktracker.discord_webhook import (
    EVENT_MATCH_END,
    EVENT_MATCH_START,
    EVENT_RACE_RESULTS,
    load_event_enabled,
    load_webhook_url,
    save_event_enabled,
    save_webhook_url,
    send_message,
)
from mktracker.gemini_client import (
    SUGGESTED_MODELS,
    load_api_key,
    load_model,
    save_api_key,
    save_model,
    verify_api_key,
)
from mktracker.state_machine import GameState, GameStateMachine
from mktracker.ocr_bundle import install_bundle, installed_bundle
from mktracker.ui.match_history import MatchHistoryView, RecordingTableDialog
from mktracker.ui.player_placements import PlayerPlacementsDialog
from mktracker.ui.recording_library import RecordingLibraryDialog
from mktracker.recording_library import VIDEO_FILTER
from mktracker.recording_quality import recording_quality
from mktracker.recording_score import score_recording
from mktracker.match_record import MATCH_FILE, MatchRecord
from mktracker.player_placements import (
    PLAYER_CORRECTIONS_FILE, load_player_corrections, video_placement_races,
)
from mktracker.video_analysis import analyze_video, finish_video_analysis, refresh_names, scan_team_layout
from mktracker.video_final_standings import scan_final_standings
from mktracker.video_result_checks import scan_results_checks
from mktracker.video_roster import roster_events
from mktracker.video_result_recovery import (
    needs_missing_board_scan, needs_result_gap_retry, recover_missing_boards, retry_result_gaps,
)
from mktracker.video_roster_scores import needs_roster_score_scan, scan_roster_scores
from mktracker.video_timeline import VideoTimeline, timestamp
from mktracker.detection.font_symbols import configured_font_path, save_font_path

_CAPTURE_DIR = "captured_frames"


def _review_timeline_entries(timeline: VideoTimeline, corrections=None) -> tuple:
    """Group saved hits beneath their race and confirmed HUD subdivision."""
    entries = []
    assigned_hits = set()
    changes = roster_events(timeline, corrections) if timeline.complete else []
    for race_index, race in enumerate(timeline.races):
        number = race_index + 1
        next_start = (timeline.races[number].start if number < len(timeline.races)
                      else timeline.duration)
        end = min(next_start, race.finish if race.finish is not None else timeline.duration)
        race_name = f"Race {number} · {race.track}"
        tip = race.review_note + "\n" + "\n".join(
            f"{place}. {name}" for place, name in race.placements)
        entries.append((race.start, race_name, race_index, tip, 0, "race"))
        markers = sorted((marker for marker in timeline.lap_markers
                          if marker["race_index"] == race_index and
                          race.start <= marker["seconds"] <= end),
                         key=lambda marker: marker["seconds"])
        children = [(marker["seconds"], 0, "lap", marker) for marker in markers]
        for hit_index, event in enumerate(timeline.hit_events):
            if race.start <= event["seconds"] <= end and event["seconds"] < next_start:
                assigned_hits.add(hit_index)
                children.append((event["seconds"], 1, "hit", event))
        if race.finish is not None:
            children.append((race.finish, 2, "finish", None))
        for seconds, _, kind, value in sorted(children, key=lambda child: child[:2]):
            if kind == "lap":
                entries.append((seconds, f"Lap {value['section']}", race_index,
                                f"HUD showed {value['section']}/{value['total']} on repeated frames.",
                                1, "lap"))
            elif kind == "hit":
                label = "Fall off track" if value["kind"] == "fall" else "Player hit"
                tip = ("Coin loss near a pure black frame." if value["kind"] == "fall"
                       else "Confirmed coin loss; review footage to verify the hit.")
                level = 2 if any(marker["seconds"] <= seconds for marker in markers) else 1
                entries.append((seconds, label, race_index, tip, level,
                                "fall" if value["kind"] == "fall" else "hit"))
            else:
                entries.append((seconds, "Finish", race_index, race.review_note, 1, "finish"))
        for change in changes:
            if change.race == number:
                entries.append((change.seconds, change.label, race_index, change.evidence, 1, "roster"))
    extra = [event for index, event in enumerate(timeline.hit_events)
             if index not in assigned_hits]
    if extra:
        entries.append((extra[0]["seconds"], "Other events", None, "", 0, "race"))
        for event in extra:
            label = "Fall off track" if event["kind"] == "fall" else "Player hit"
            entries.append((event["seconds"], label, None,
                            "Confirmed coin loss outside a detected race.", 1,
                            "fall" if event["kind"] == "fall" else "hit"))
    return tuple(entries)


class _VerifyThread(QThread):
    """Runs the Gemini API key health check off the main thread."""
    finished = Signal(bool, str)  # (ok, message)

    def __init__(self, key: str, model: str) -> None:
        super().__init__()
        self._key = key
        self._model = model

    def run(self) -> None:
        ok, msg = verify_api_key(self._key, self._model)
        self.finished.emit(ok, msg)


class _WebhookPingThread(QThread):
    """Posts a test message to a Discord webhook off the main thread."""
    finished = Signal(bool, str)  # (ok, message)

    def __init__(self, url: str) -> None:
        super().__init__()
        self._url = url

    def run(self) -> None:
        import time

        unix_ts = int(time.time())
        embed = {
            "title": "🏁 Webhook Connected",
            "description": (
                "MKWorld Tracker is successfully connected to this channel.\n"
                "Live race updates will appear here during matches."
            ),
            "color": 0x2ECC71,
            "fields": [
                {"name": "Status", "value": "✅ Online", "inline": True},
                {"name": "Source", "value": "Settings → Send Test", "inline": True},
                {
                    "name": "Sent",
                    "value": f"<t:{unix_ts}:F> (<t:{unix_ts}:R>)",
                    "inline": False,
                },
            ],
            "footer": {"text": "MKWorld Tracker"},
        }
        ok, msg = send_message(
            self._url,
            embeds=[embed],
            username="MKWorld Tracker",
        )
        self.finished.emit(ok, msg)

logger = logging.getLogger(__name__)

_FRAME_INTERVAL_MS = 33  # ~30 fps
_DETECT_EVERY_N_FRAMES = 15  # run detection every ~500 ms
_DETECT_FAST_N_FRAMES = 3   # faster sampling during race results reading


class _VideoAnalysisThread(QThread):
    progress = Signal(object)
    failed = Signal(str)
    name_progress = Signal(int, int)

    def __init__(self, source: str, *, names_only: bool = False, scan_only: bool = False) -> None:
        super().__init__()
        self.source = source
        self.names_only = names_only
        self.scan_only = scan_only
        self.had_error = False

    def run(self) -> None:
        try:
            def publish(timeline):
                self.progress.emit(copy.deepcopy(timeline))

            def check_final(timeline):
                if scan_team_layout(timeline, cancelled=self.isInterruptionRequested):
                    publish(timeline)
                if scan_results_checks(timeline, cancelled=self.isInterruptionRequested):
                    publish(timeline)
                retry_result_gaps(timeline, progress=publish, cancelled=self.isInterruptionRequested)
                recover_missing_boards(timeline, progress=publish, cancelled=self.isInterruptionRequested)
                if scan_final_standings(timeline, cancelled=self.isInterruptionRequested):
                    publish(timeline)
                    if needs_missing_board_scan(timeline):
                        recover_missing_boards(timeline, progress=publish, cancelled=self.isInterruptionRequested)
                if scan_roster_scores(timeline, cancelled=self.isInterruptionRequested):
                    publish(timeline)

            if self.names_only:
                capture = VideoCapture()
                if not capture.open_file(self.source):
                    raise ValueError(f"Cannot open video: {self.source}")
                timeline = VideoTimeline.load(self.source, capture.duration)
                capture.close()
                completed = 0
                def updated(timeline):
                    nonlocal completed
                    completed += 1
                    publish(timeline)
                    self.name_progress.emit(completed, len(timeline.races))
                refresh_names(timeline, progress=updated, cancelled=self.isInterruptionRequested)
                check_final(timeline)
                return
            if self.scan_only:
                capture = VideoCapture()
                if not capture.open_file(self.source):
                    raise ValueError(f"Cannot open video: {self.source}")
                timeline = VideoTimeline.load(self.source, capture.duration)
                capture.close()
            else:
                timeline = analyze_video(self.source,
                                         cancelled=self.isInterruptionRequested,
                                         progress=publish)
            if timeline.complete:
                check_final(timeline)
            finish_video_analysis(timeline, progress=publish, cancelled=self.isInterruptionRequested)
        except Exception as exc:
            self.had_error = True
            logger.exception("Video analysis failed")
            self.failed.emit(str(exc))


class _OcrInstallThread(QThread):
    def run(self) -> None:
        try:
            install_bundle(interrupted=self.isInterruptionRequested)
        except InterruptedError:
            return
        except (OSError, ValueError, BadZipFile, RuntimeError, HTTPException):
            logger.warning("Could not install local OCR checkpoints", exc_info=True)


class MainWindow(QMainWindow):
    def __init__(self, initial_video: str | None = None, *, auto_install_ocr: bool = False) -> None:
        super().__init__()
        self.setWindowTitle("MKWorld Tracker")
        self.resize(1280, 800)

        self._capture = VideoCapture()
        self._live_capture = VideoCapture()
        self._live_reader = LiveFrameReader()
        self._live_open_future = None
        self._live_open_label = ""
        self._live_last_frame: np.ndarray | None = None
        self._sources: list[dict] = []
        self._sources_loaded = False

        self._state_machine = GameStateMachine()
        self._live_runner = LiveTrackingRunner(self._state_machine)
        self._seen_live_settings = None
        self._manual_live_settings = None
        self._manual_start_future = None
        self._frame_count = 0
        self._last_live_detection_at = float("-inf")
        self._last_frame: np.ndarray | None = None
        self._paused = False
        self._playback_clock: tuple[float, float] | None = None
        self._review_runner = ReviewPlaybackRunner()
        self._review_display_seconds: float | None = None
        self._last_review_decode_tick = -1
        self._timeline: VideoTimeline | None = None
        self._analysis_thread: _VideoAnalysisThread | None = None
        self._retired_analysis_threads: list[_VideoAnalysisThread] = []
        self._queued_analysis = None
        self._ocr_install_thread: _OcrInstallThread | None = None
        self._ocr_deferred_analysis: tuple[str, bool, bool] | None = None
        self._closing = False
        self._selected_video_race = 0
        self._review_follow_suspended_until = 0.0
        self._timeline_follow_times: list[float] = []
        self._timeline_follow_rows: list[int] = []
        self._rendered_names_signature = None
        self._position_reader = HudPositionReader()
        self._coin_reader = HudCoinReader()
        self._lap_reader = HudLapReader()
        self._item_reader = HudItemReader()

        self._recording_library = RecordingLibraryDialog(self, can_analyze=self._can_start_batch)
        self._recording_library.open_recording.connect(self.open_video)
        self._recording_library.open_race.connect(self._open_library_race)
        self._recording_library.batch_started.connect(self._on_library_batch_started)
        self._recording_library.batch_finished.connect(self._on_library_batch_finished)
        self._recording_library.settled.connect(self.close)
        self._build_ui()
        self._live_placements = PlayerPlacementsDialog(self)
        self._review_placements = PlayerPlacementsDialog(self)
        self._recording_table = RecordingTableDialog(self)
        self._live_placements.correctionsChanged.connect(self._live_names_changed)
        self._review_placements.correctionsChanged.connect(self._refresh_visible_recording_table)
        self._review_placements.correctionsChanged.connect(lambda _path: self._render_video_timeline())
        self._live_placements_stamp = None
        self._placements_timer = QTimer(self)
        self._placements_timer.timeout.connect(self._refresh_live_placements)
        self._placements_timer.start(500)
        if not initial_video:
            self._refresh_sources()

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._update_frame)
        self._timer.start(_FRAME_INTERVAL_MS)
        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self._update_live_frame)
        self._live_timer.start(_FRAME_INTERVAL_MS)
        if auto_install_ocr:
            self._start_ocr_setup()
        if initial_video:
            self.open_video(initial_video)

    def _start_ocr_setup(self) -> None:
        if self._closing or self._ocr_install_thread is not None:
            return
        if not needs_ocr_bundle():
            self._show_ocr_status()
            return
        self._ocr_setup_btn.setEnabled(False)
        self._ocr_status.setText("Downloading the dark and color OCR checkpoints from GitHub…")
        self.statusBar().showMessage("Downloading local OCR checkpoints…", 5000)
        self._ocr_install_thread = _OcrInstallThread(self)
        self._ocr_install_thread.finished.connect(self._finish_ocr_setup)
        self._ocr_install_thread.start()

    def _show_ocr_status(self) -> None:
        installed = installed_bundle()
        if ocr_runtime_configured():
            status = f"OCR checkpoints installed ({installed[0]})." if installed else "OCR checkpoints configured."
        else:
            status = "OCR checkpoints available. Set the PaddleOCR runtime paths in .env."
        self._ocr_status.setText(status)
        self._ocr_setup_btn.hide()

    def _finish_ocr_setup(self) -> None:
        thread = self._ocr_install_thread
        self._ocr_install_thread = None
        thread.deleteLater()
        if self._closing:
            self.close()
            return
        if needs_ocr_bundle():
            message = "OCR download failed. Retry in Settings → Local OCR."
            self._ocr_status.setText("OCR download failed. Check your connection and retry.")
            self._ocr_setup_btn.setText("Retry OCR Download")
            self._ocr_setup_btn.setEnabled(True)
        else:
            self._show_ocr_status()
            self._live_runner.command(self._state_machine.refresh_ocr_models)
            message = self._ocr_status.text()
        self.statusBar().showMessage(message, 8000)
        if deferred := self._ocr_deferred_analysis:
            self._ocr_deferred_analysis = None
            if deferred[0] == self._capture.file_path:
                self._start_video_analysis(names_only=deferred[1], scan_only=deferred[2])

    def eventFilter(self, watched, event) -> bool:
        if (watched in getattr(self, "_review_interaction_widgets", ())
                and event.type() in (QEvent.Type.Wheel, QEvent.Type.MouseButtonPress,
                                     QEvent.Type.MouseButtonDblClick, QEvent.Type.KeyPress,
                                     QEvent.Type.TouchBegin)):
            self._review_follow_suspended_until = time.monotonic() + 5
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # --- top-level tabs: Live View / Match History / Settings ---
        self._main_tabs = QTabWidget()
        self._live_view_tab = self._build_live_view()
        self._main_tabs.addTab(self._live_view_tab, "Live View")
        self._video_review_tab = self._build_video_review()
        self._main_tabs.addTab(self._video_review_tab, "Video Review")
        self._history_view = MatchHistoryView(state_machine=self._state_machine)
        self._main_tabs.addTab(self._history_view, "Match History")
        self._main_tabs.addTab(self._build_api_settings_panel(), "Settings")
        self._main_tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self._main_tabs, stretch=1)

        self.setStatusBar(QStatusBar())

    def _build_live_view(self) -> QWidget:
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        # --- toolbar row (lives inside the Live View tab) ---
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        source_label = QLabel("Video source:")
        toolbar.addWidget(source_label)

        self._combo = QComboBox()
        self._combo.setMinimumWidth(200)
        self._combo.setPlaceholderText("Select a video source…")
        self._combo.currentIndexChanged.connect(self._on_source_changed)
        toolbar.addWidget(self._combo)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_sources)
        toolbar.addWidget(refresh_btn)

        toolbar.addStretch()

        self._race_label = QLabel()
        self._race_label.setStyleSheet("QLabel { font-weight: bold; font-size: 13px; }")
        toolbar.addWidget(self._race_label)

        self._state_label = QLabel()
        self._state_label.setStyleSheet("QLabel { font-weight: bold; font-size: 13px; }")
        self._update_state_label()
        toolbar.addWidget(self._state_label)

        self._gemini_indicator = QLabel("●")
        self._gemini_indicator.setToolTip("Gemini API: unknown")
        self._gemini_indicator.setStyleSheet("QLabel { color: #888; font-size: 16px; }")
        toolbar.addWidget(self._gemini_indicator)

        actionbar = QHBoxLayout()
        actionbar.addStretch()
        start_manual_btn = QPushButton("Start Manual Match")
        start_manual_btn.setToolTip(
            "Begin a manual match session using the current Match settings. "
            "Required to persist data when advancing past WAITING_FOR_MATCH "
            "without real settings detection."
        )
        start_manual_btn.clicked.connect(self._on_start_manual_match)
        actionbar.addWidget(start_manual_btn)

        advance_btn = QPushButton("Advance State")
        advance_btn.setToolTip(
            "Move to the next tracking step. From Race Results, process the collected frames, "
            "save corroborated placements, and look for final standings after the last race."
        )
        advance_btn.clicked.connect(self._on_advance)
        actionbar.addWidget(advance_btn)

        reset_btn = QPushButton("Reset State")
        reset_btn.clicked.connect(self._on_reset)
        actionbar.addWidget(reset_btn)

        capture_btn = QPushButton("Capture Frame")
        capture_btn.clicked.connect(self._on_capture)
        actionbar.addWidget(capture_btn)
        placements_btn = QPushButton("Player Placements…")
        placements_btn.clicked.connect(self._show_live_placements)
        actionbar.addWidget(placements_btn)

        outer.addLayout(toolbar)
        outer.addLayout(actionbar)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["Worldwides", "Time Trial", "Custom Room"])
        self._mode_combo.setCurrentText("Custom Room")
        self._mode_combo.setToolTip("Choose the mode before starting a session.")
        mode_row.addWidget(self._mode_combo)
        self._mode_status = QLabel()
        self._mode_status.setWordWrap(True)
        mode_row.addWidget(self._mode_status, stretch=1)
        outer.addLayout(mode_row)
        self._match_controls = (start_manual_btn, advance_btn, reset_btn)

        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(8)

        # --- video display ---
        self._video_label = QLabel()
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        self._video_label.setMinimumSize(1, 1)
        self._video_label.setText("No source selected")
        self._video_label.setStyleSheet(
            "background-color: #111; color: #555; font-size: 16px;"
        )
        content.addWidget(self._video_label, stretch=1)

        # --- right panel: match settings editor ---
        match_panel = self._build_settings_panel()
        match_panel.setFixedWidth(270)
        self._match_panel = match_panel
        content.addWidget(match_panel)

        outer.addLayout(content, stretch=1)
        self._mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self._on_mode_changed()
        return container

    def _build_video_review(self) -> QWidget:
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        toolbar = QHBoxLayout()
        open_btn = QPushButton("Open Video…")
        open_btn.clicked.connect(self._choose_video)
        toolbar.addWidget(open_btn)
        library_btn = QPushButton("Recording Library…")
        library_btn.clicked.connect(self._show_recording_library)
        toolbar.addWidget(library_btn)
        toolbar.addWidget(QLabel("Mode:"))
        self._review_mode_combo = QComboBox()
        self._review_mode_combo.addItems(["Worldwides", "Time Trial", "Custom Room"])
        self._review_mode_combo.setCurrentText("Custom Room")
        self._review_mode_combo.currentTextChanged.connect(self._on_review_mode_changed)
        toolbar.addWidget(self._review_mode_combo)
        self._review_filename = QLabel("No video selected")
        self._review_filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(self._review_filename, stretch=1)
        self._review_placements_btn = QPushButton("Player Placements…")
        self._review_placements_btn.setEnabled(False)
        self._review_placements_btn.clicked.connect(self._show_review_placements)
        toolbar.addWidget(self._review_placements_btn)
        self._review_table_btn = QPushButton("View Table")
        self._review_table_btn.setEnabled(False)
        self._review_table_btn.clicked.connect(self._show_recording_table)
        toolbar.addWidget(self._review_table_btn)
        self._review_details_btn = QPushButton("Hide details")
        self._review_details_btn.clicked.connect(self._toggle_review_details)
        toolbar.addWidget(self._review_details_btn)
        outer.addLayout(toolbar)
        hud_row = QHBoxLayout()
        hud_row.setSpacing(12)
        self._review_position = QLabel("Race position: —")
        self._review_position.setStyleSheet("font-size: 16px; font-weight: bold; padding: 2px;")
        self._review_position.setToolTip("Local HUD reading for this video frame. A dash means the position is hidden or uncertain.")
        hud_row.addWidget(self._review_position)
        self._review_coins = QLabel("Coins: —")
        self._review_coins.setStyleSheet("font-size: 16px; font-weight: bold; padding: 2px;")
        self._review_coins.setToolTip("Local coin count for this frame. A dash means the HUD is hidden or uncertain.")
        hud_row.addWidget(self._review_coins)
        self._review_laps = QLabel("Lap / checkpoint: —")
        self._review_laps.setStyleSheet("font-size: 16px; font-weight: bold; padding: 2px;")
        self._review_laps.setToolTip("Current lap or checkpoint fraction read from this frame. A dash means the HUD is hidden or uncertain.")
        hud_row.addWidget(self._review_laps)
        self._review_item = QLabel("Item: — · Pocket: —")
        self._review_item.setStyleSheet("font-size: 16px; font-weight: bold; padding: 2px;")
        self._review_item.setToolTip("Current main item slot. A dash means hidden or uncertain; Empty means a visible vacant slot.")
        self._review_item.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        hud_row.addWidget(self._review_item, stretch=1)
        outer.addLayout(hud_row)
        event_row = QHBoxLayout()
        self._review_hit = QLabel("Hit event: —")
        self._review_hit.setToolTip("Saved coin-loss and fall cues near the current video time.")
        event_row.addWidget(self._review_hit, stretch=1)
        outer.addLayout(event_row)

        content = QHBoxLayout()
        content.setSpacing(8)
        self._review_video_label = QLabel("Open a video to review recorded gameplay")
        self._review_video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._review_video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._review_video_label.setMinimumSize(1, 1)
        self._review_video_label.setStyleSheet("background-color: #111; color: #888; font-size: 16px;")
        content.addWidget(self._review_video_label, stretch=1)
        self._review_details = QWidget()
        self._review_details_expanded = True
        self._review_details.setFixedWidth(330)
        details_layout = QVBoxLayout(self._review_details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(6)
        self._timeline_list = QListWidget()
        self._timeline_list.setMinimumHeight(120)
        self._timeline_list.setToolTip("Click a timeline entry to review its footage.")
        self._timeline_list.itemClicked.connect(self._review_timeline_item)
        details_layout.addWidget(self._timeline_list, stretch=1)
        self._roster_evidence = QTextBrowser()
        self._roster_evidence.setAccessibleName("Roster change evidence")
        self._roster_evidence.setMaximumHeight(125)
        self._roster_evidence.hide()
        details_layout.addWidget(self._roster_evidence)
        self._timeline_list.currentItemChanged.connect(self._show_roster_evidence)
        self._names_group = QGroupBox("Detected results (OCR)")
        self._names_group.setMinimumHeight(120)
        names_layout = QVBoxLayout(self._names_group)
        self._names_list = QListWidget()
        names_layout.addWidget(self._names_list)
        details_layout.addWidget(self._names_group, stretch=1)
        self._review_interaction_widgets = (
            self._timeline_list, self._timeline_list.viewport(),
            self._timeline_list.verticalScrollBar(),
            self._names_list, self._names_list.viewport(),
            self._names_list.verticalScrollBar(),
        )
        for widget in self._review_interaction_widgets:
            widget.installEventFilter(self)
        content.addWidget(self._review_details)
        outer.addLayout(content, stretch=1)

        playback = QHBoxLayout()
        self._back_three_btn = QPushButton("◀ 3s")
        self._back_three_btn.setToolTip("Back 3 seconds")
        self._back_three_btn.clicked.connect(lambda: self._seek_relative(-3))
        playback.addWidget(self._back_three_btn)
        self._play_btn = QPushButton("Play")
        self._play_btn.clicked.connect(self._toggle_playback)
        playback.addWidget(self._play_btn)
        self._forward_three_btn = QPushButton("3s ▶")
        self._forward_three_btn.setToolTip("Forward 3 seconds")
        self._forward_three_btn.clicked.connect(lambda: self._seek_relative(3))
        playback.addWidget(self._forward_three_btn)
        self._seek_slider = QSlider(Qt.Orientation.Horizontal)
        self._seek_slider.sliderReleased.connect(self._seek_from_slider)
        playback.addWidget(self._seek_slider, stretch=1)
        self._video_time = QLabel("0:00:00 / 0:00:00")
        playback.addWidget(self._video_time)
        self._analyze_btn = QPushButton("Analyze Video")
        self._analyze_btn.clicked.connect(self._start_video_analysis)
        playback.addWidget(self._analyze_btn)
        self._refresh_names_btn = QPushButton("Refresh Names")
        self._refresh_names_btn.setToolTip("Re-read names from the detected race results without rescanning the full video.")
        self._refresh_names_btn.clicked.connect(lambda: self._start_video_analysis(names_only=True))
        playback.addWidget(self._refresh_names_btn)
        outer.addLayout(playback)
        self._analysis_status = QLabel("Open a video to build a reviewable race timeline.")
        self._analysis_status.setWordWrap(True)
        outer.addWidget(self._analysis_status)
        self._analysis_progress = QProgressBar()
        self._analysis_progress.setRange(0, 1000)
        self._analysis_progress.setValue(0)
        self._analysis_progress.setFormat("%p% analyzed")
        self._analysis_progress.hide()
        outer.addWidget(self._analysis_progress)
        self._set_playback_enabled(False)
        return container

    def _toggle_review_details(self) -> None:
        self._review_details_expanded = not self._review_details_expanded
        self._review_details.setVisible(self._review_details_expanded)
        self._review_details_btn.setText("Hide details" if self._review_details_expanded else "Show details")
        if self._last_frame is not None:
            QTimer.singleShot(0, lambda: self._paint_frame(self._last_frame))

    def _set_playback_enabled(self, enabled: bool) -> None:
        self._back_three_btn.setEnabled(enabled)
        self._play_btn.setEnabled(enabled)
        self._forward_three_btn.setEnabled(enabled)
        self._seek_slider.setEnabled(enabled)
        can_analyze = self._review_mode_combo.currentText() == "Custom Room" and not self._recording_library.batch_running
        self._analyze_btn.setEnabled(enabled and can_analyze)
        self._refresh_names_btn.setEnabled(enabled and bool(self._timeline and self._timeline.races)
                                          and can_analyze)

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open gameplay video", "", VIDEO_FILTER)
        if path:
            self.open_video(path)

    def _show_recording_library(self) -> None:
        self._recording_library.show()
        self._recording_library.refresh()
        self._recording_library.activateWindow()

    def _open_library_race(self, source: str, number: int, seconds: float) -> None:
        current = self._capture.file_path
        if not current or Path(current).resolve() != Path(source).resolve():
            if not self.open_video(source):
                return
        self._main_tabs.setCurrentWidget(self._video_review_tab)
        self._review_mode_combo.setCurrentText("Custom Room")
        if not self._review_details_expanded:
            self._toggle_review_details()
        self._review_follow_suspended_until = time.monotonic() + 5
        self._paused = True
        self._play_btn.setText("Play")
        self._show_video_names(number - 1)
        self._seek_video(seconds)

    def _can_start_batch(self) -> bool:
        return (not self._closing and not self._retired_analysis_threads and
                not (self._ocr_install_thread is not None and ocr_runtime_configured()) and
                not (self._analysis_thread and self._analysis_thread.isRunning()))

    def _on_library_batch_started(self) -> None:
        self._set_playback_enabled(bool(self._capture.file_path))

    def _on_library_batch_finished(self) -> None:
        if self._closing:
            return
        source = self._capture.file_path
        if source:
            try:
                self._accept_video_timeline(VideoTimeline.load(source, self._capture.duration))
            except OSError:
                logger.warning("Could not reload recording after batch analysis: %s", source, exc_info=True)
        self._set_playback_enabled(bool(source))

    def _stop_video_analysis(self) -> None:
        self._queued_analysis = None
        self._ocr_deferred_analysis = None
        if self._analysis_thread and self._analysis_thread.isRunning():
            thread = self._analysis_thread
            # Keep a reference until QThread has finished. Its signals are
            # ignored by the existing sender guards after detaching it.
            self._retired_analysis_threads.append(thread)
            thread.requestInterruption()
        self._analysis_thread = None
        self._review_mode_combo.setEnabled(True)

    def _on_retired_analysis_finished(self) -> None:
        thread = self.sender()
        if thread not in self._retired_analysis_threads:
            return
        self._retired_analysis_threads.remove(thread)
        thread.deleteLater()
        if self._closing:
            self.close()
        elif not self._retired_analysis_threads and self._queued_analysis is not None:
            source, names_only, scan_only = self._queued_analysis
            self._queued_analysis = None
            if source == self._capture.file_path:
                self._start_video_analysis(names_only=names_only, scan_only=scan_only)

    def open_video(self, path: str) -> bool:
        capture = VideoCapture()
        try:
            if not capture.open_file(path) or (frame := capture.read_frame()) is None:
                raise ValueError("No readable video frames")
            timeline = VideoTimeline.load(path, capture.duration)
        except (OSError, ValueError, cv2.error) as exc:
            capture.close()
            logger.warning("Could not open video %s: %s", path, exc)
            self.statusBar().showMessage(f"Could not open video: {path}", 8000)
            return False

        self._review_runner.invalidate()
        self._stop_video_analysis()
        self._capture.close()
        self._capture = capture
        self._timeline = timeline
        self._main_tabs.setCurrentWidget(self._video_review_tab)
        self._review_filename.setText(Path(path).name)
        width, height = self._capture.resolution
        self._review_filename.setToolTip(
            f"{Path(path).resolve()}\n{width}×{height} source"
            + ("\nName OCR is tuned for 1920×1080; a 1080p recording may read more clearly."
               if width < 1920 or height < 1080 else "")
        )
        self._rendered_timeline_entries = None
        self._rendered_timeline_source = None
        self._timeline_follow_times = []
        self._timeline_follow_rows = []
        self._rendered_names_signature = None
        self._review_follow_suspended_until = 0.0
        self._selected_video_race = 0
        self._seek_slider.setRange(0, round(self._capture.duration * 1000))
        # Full-resolution HUD matching can exceed a 60 fps frame budget.
        # The wall clock still selects the source frame, so a steady 30 fps
        # preview preserves playback speed without saturating the UI thread.
        # Publish completed HUD jobs promptly; decoding is separately limited
        # to 30 fps below so this polling interval cannot saturate playback.
        self._timer.setInterval(10)
        self._set_playback_enabled(True)
        self._playback_clock = None
        self._last_review_decode_tick = -1
        self._paused = True
        self._play_btn.setText("Play")
        self._show_review_frame(frame, self._capture.position)
        self._render_video_timeline()
        self._on_review_mode_changed()
        self.statusBar().showMessage(f"Video: {path}")
        if self._review_mode_combo.currentText() == "Custom Room":
            if not self._timeline.complete:
                self._start_video_analysis()
            elif (self._timeline.needs_team_scan or self._timeline.needs_final_card_scan
                  or needs_roster_score_scan(self._timeline)
                  or needs_result_gap_retry(self._timeline) or needs_missing_board_scan(self._timeline)
                  or self._timeline.hit_scan_version < HIT_SCAN_VERSION):
                self._start_video_analysis(scan_only=True)
        return True

    def _toggle_playback(self) -> None:
        if self._capture.file_path:
            if self._review_seconds >= self._capture.duration - 1 / self._capture.fps:
                self._capture.seek(0)
                self._review_display_seconds = 0.
            self._paused = not self._paused
            self._review_runner.invalidate()
            self._playback_clock = None if self._paused else (time.monotonic(), self._review_seconds)
            self._play_btn.setText("Play" if self._paused else "Pause")

    def _seek_from_slider(self) -> None:
        self._seek_video(self._seek_slider.value() / 1000, follow_timeline=True)

    def _seek_relative(self, seconds: float) -> None:
        if not self._capture.file_path:
            return
        last_frame = max(0., self._capture.duration - 1 / self._capture.fps)
        target = max(0., min(self._review_seconds + seconds, last_frame))
        self._seek_video(target, follow_timeline=True)

    def _seek_video(self, seconds: float, *, follow_timeline: bool = False) -> None:
        self._review_runner.invalidate()
        self._last_review_decode_tick = -1
        self._capture.seek(seconds)
        self._playback_clock = None
        was_paused = self._paused
        self._paused = False
        self._update_frame()
        self._paused = was_paused
        if not was_paused:
            self._playback_clock = (time.monotonic(), self._review_seconds)
        if follow_timeline:
            self._follow_review_timeline(explicit_seek=True)

    def _start_video_analysis(self, *, names_only: bool = False, scan_only: bool = False) -> None:
        if (self._closing or not self._capture.file_path
                or self._review_mode_combo.currentText() != "Custom Room"):
            return
        if self._ocr_install_thread is not None and ocr_runtime_configured():
            self._ocr_deferred_analysis = (self._capture.file_path, names_only, scan_only)
            self._analysis_status.setText("Waiting for the local OCR download. Playback is available.")
            return
        if self._recording_library.batch_running:
            self.statusBar().showMessage("Recording Library batch analysis is running.", 5000)
            return
        if self._analysis_thread and self._analysis_thread.isRunning():
            if names_only and self._analysis_thread.scan_only:
                self._stop_video_analysis()
            else:
                return
        if self._retired_analysis_threads:
            self._queued_analysis = (self._capture.file_path, names_only, scan_only)
            self._analysis_status.setText("Finishing the previous analysis before starting the new request…")
            return
        self._analysis_thread = _VideoAnalysisThread(self._capture.file_path,
                                                     names_only=names_only, scan_only=scan_only)
        self._analysis_thread.progress.connect(self._on_video_progress)
        self._analysis_thread.failed.connect(self._on_video_analysis_failed)
        self._analysis_thread.name_progress.connect(self._on_name_progress)
        self._analysis_thread.finished.connect(self._on_video_analysis_finished)
        self._analysis_thread.finished.connect(self._on_retired_analysis_finished)
        self._analysis_thread.start()
        self._analysis_progress.setRange(0, 1000)
        self._analysis_progress.setValue(0)
        self._analysis_progress.setFormat("%p% · Refreshing names…" if names_only else
                                          "Checking saved race results…" if scan_only else
                                          "%p% analyzed · Starting…")
        self._analysis_progress.show()
        self._review_mode_combo.setEnabled(False)
        self._analyze_btn.setEnabled(False)
        self._refresh_names_btn.setEnabled(scan_only and bool(self._timeline and self._timeline.races))
        self._analysis_status.setText("Refreshing saved race names…" if names_only else
                                      "Checking recorded team results and HUD cues…" if scan_only else
                                      "Analyzing video locally… You can play, pause, and seek while analysis runs.")

    def _on_name_progress(self, completed: int, total: int) -> None:
        if self.sender() is not self._analysis_thread:
            return
        self._analysis_progress.setRange(0, max(1, total))
        self._analysis_progress.setValue(completed)
        self._analysis_progress.setFormat(f"%p% · Names refreshed for {completed} / {total} races")

    def _on_video_analysis_failed(self, error: str) -> None:
        if self.sender() is not None and self.sender() is not self._analysis_thread:
            return
        self._analysis_status.setText(f"Analysis failed: {error}")
        if self._analysis_progress.maximum() == 0:
            self._analysis_progress.setRange(0, 1000)
            self._analysis_progress.setValue(0)
        self._analysis_progress.setFormat("Analysis failed · %p% analyzed")

    def _on_video_analysis_finished(self) -> None:
        if self.sender() is not self._analysis_thread:
            return
        self._analyze_btn.setEnabled(bool(self._capture.file_path) and self._review_mode_combo.currentText() == "Custom Room")
        self._review_mode_combo.setEnabled(True)
        self._refresh_names_btn.setEnabled(bool(self._timeline and self._timeline.races)
                                          and self._review_mode_combo.currentText() == "Custom Room")
        if self._analysis_thread.names_only and not self._analysis_thread.had_error and not self._analysis_thread.isInterruptionRequested():
            self._analysis_progress.setRange(0, 1000)
            self._analysis_progress.setValue(1000)
            self._analysis_progress.setFormat("100% · Names refreshed")
        if (self._analysis_thread.names_only and self._timeline and self._timeline.complete
                and self._timeline.hit_scan_version < HIT_SCAN_VERSION):
            QTimer.singleShot(250, lambda: self._start_video_analysis(scan_only=True)
                              if self.isVisible() and self._timeline
                              and self._timeline.hit_scan_version < HIT_SCAN_VERSION else None)

    def _on_video_progress(self, timeline: VideoTimeline) -> None:
        if self.sender() is not None and self.sender() is not self._analysis_thread:
            return
        self._accept_video_timeline(timeline)

    def _accept_video_timeline(self, timeline: VideoTimeline) -> None:
        if timeline.source != str(Path(self._capture.file_path or ".").resolve()):
            return
        self._timeline = timeline
        self._render_video_timeline()
        if self._review_placements.isVisible():
            self._refresh_review_placements()
        self._refresh_visible_recording_table()
        if self._paused:
            self._update_review_position(self._last_frame)

    def _show_live_placements(self) -> None:
        self._live_placements.show()
        self._refresh_live_placements()
        self._live_placements.activateWindow()

    def _refresh_live_placements(self) -> None:
        dialog = self._live_placements
        if not dialog.isVisible():
            return
        directory = self._state_machine.current_match_dir
        if directory is None:
            self._live_placements_stamp = None
            dialog.set_session(None, "Live View · No match tracked yet", [])
            return
        try:
            stat = (directory / MATCH_FILE).stat()
            correction_path = directory / PLAYER_CORRECTIONS_FILE
            try:
                correction_stat = correction_path.stat()
                correction_stamp = (correction_stat.st_mtime_ns, correction_stat.st_size)
            except FileNotFoundError:
                correction_stamp = None
            stamp = (directory, stat.st_mtime_ns, stat.st_size, correction_stamp)
            if stamp == self._live_placements_stamp:
                return
            record = MatchRecord.load(directory)
        except (OSError, ValueError, KeyError):
            if not self._live_placements_stamp or self._live_placements_stamp[0] != directory:
                dialog.set_session(None, "Live View · Waiting for the saved match", [])
            return
        self._live_placements_stamp = stamp
        dialog.set_session(correction_path, f"Live View · Match {record.match_id}", [],
                           team_rule=record.settings.teams, live_record=record)

    def _live_names_changed(self, path: Path) -> None:
        self._live_runner.command(self._state_machine.refresh_match_table, path.parent)
        if self._main_tabs.currentWidget() is self._history_view:
            self._history_view.refresh()

    def _show_review_placements(self) -> None:
        self._refresh_review_placements()
        self._review_placements.show()
        self._review_placements.activateWindow()

    def _refresh_review_placements(self) -> None:
        timeline = self._timeline
        if timeline is None or self._review_mode_combo.currentText() != "Custom Room":
            self._review_placements.set_session(None, "Video Review · Open a Custom Room recording", [])
            return
        self._review_placements.set_session(timeline.player_corrections_path,
                                            f"Video Review · {Path(timeline.source).name}",
                                            video_placement_races(timeline))

    def _show_recording_table(self) -> None:
        if (self._timeline and self._timeline.complete and
                (self._timeline.needs_team_scan or self._timeline.needs_final_card_scan
                 or needs_roster_score_scan(self._timeline) or needs_result_gap_retry(self._timeline)
                 or needs_missing_board_scan(self._timeline))):
            self._start_video_analysis(scan_only=True)
        self._refresh_recording_table()
        self._recording_table.show()
        self._recording_table.activateWindow()

    def _refresh_visible_recording_table(self, _path: Path | None = None) -> None:
        if self._recording_table.isVisible():
            self._refresh_recording_table()

    def _refresh_recording_table(self) -> None:
        timeline = self._timeline
        if timeline is None or self._review_mode_combo.currentText() != "Custom Room":
            self._recording_table.set_session("", [], {})
            return
        try:
            corrections = load_player_corrections(timeline.player_corrections_path)
        except (OSError, ValueError):
            logger.warning("Could not load recording player corrections", exc_info=True)
            corrections = {}
        self._recording_table.set_session(
            timeline.source, video_placement_races(timeline), corrections,
            checking_teams=timeline.needs_team_scan,
            audit=recording_quality(timeline, corrections)
            if timeline.final_team_totals or timeline.final_card or timeline.rules_race_count is not None else None,
            final=timeline.final_card, final_status=timeline.final_card_status,
            score=score_recording(timeline, corrections), expected_races=timeline.rules_race_count,
        )

    def _render_video_timeline(self) -> None:
        if not self._timeline:
            self._timeline_list.clear()
            self._rendered_timeline_entries = None
            self._rendered_timeline_source = None
            self._timeline_follow_times = []
            self._timeline_follow_rows = []
            return
        t = self._timeline
        self._analysis_progress.setVisible(self._review_mode_combo.currentText() == "Custom Room")
        scanning_hits = (t.complete and t.hit_scan_version < HIT_SCAN_VERSION
                         and self._analysis_thread is not None and self._analysis_thread.isRunning()
                         and not self._analysis_thread.names_only)
        if t.duration > 0 or t.complete:
            self._analysis_progress.setRange(0, 1000)
            value = (min(999, max(0, int(1000 * t.hit_scanned_until / t.duration)))
                     if scanning_hits and t.duration else 1000 if t.complete else
                     min(999, max(0, int(1000 * t.analyzed_until / t.duration))))
            self._analysis_progress.setValue(value)
            self._analysis_progress.setFormat(
                "%p% · Scanning HUD cues" if scanning_hits else
                "100% · Analysis complete" if t.complete else
                f"%p% analyzed · {timestamp(t.analyzed_until)} / {timestamp(t.duration)}"
            )
        else:
            self._analysis_progress.setRange(0, 0)
            self._analysis_progress.setFormat("Analyzing…")
        state = (f"Scanning HUD cues through {timestamp(t.hit_scanned_until)} / {timestamp(t.duration)}"
                 if scanning_hits else "Analysis complete" if t.complete else
                 f"Analyzed through {timestamp(t.analyzed_until)} / {timestamp(t.duration)}")
        width, height = self._capture.resolution
        resolution_note = (f" · {width}×{height} source; name OCR may be less accurate below 1080p"
                           if width < 1920 or height < 1080 else "")
        preview_note = ("Course preview times are sampled; "
                        if any(race.track != "Result clip" for race in t.races) else "")
        self._analysis_status.setText(f"{state} · {len(t.races)} races · {len(t.hit_events)} hit events{resolution_note} · Click an entry to review. {preview_note}OCR results need review.")
        corrections = None
        if t.complete:
            try:
                corrections = load_player_corrections(t.player_corrections_path)
            except (OSError, ValueError):
                pass
        entries = _review_timeline_entries(t, corrections)
        if (entries != getattr(self, "_rendered_timeline_entries", None)
                or t.source != getattr(self, "_rendered_timeline_source", None)):
            same_source = t.source == getattr(self, "_rendered_timeline_source", None)
            scrollbar = self._timeline_list.verticalScrollBar()
            scroll_position = scrollbar.value() if same_source else 0
            selected = self._timeline_list.currentItem() if same_source else None
            selected_key = ((selected.data(Qt.ItemDataRole.UserRole), selected.text())
                            if selected else None)
            self._timeline_list.clear()
            for seconds, label, race_index, tip, level, kind in entries:
                item = QListWidgetItem(f"{'    ' * level}{label}  ·  {timestamp(seconds)}")
                item.setData(Qt.ItemDataRole.UserRole, seconds)
                item.setData(Qt.ItemDataRole.UserRole + 1, race_index)
                item.setData(Qt.ItemDataRole.UserRole + 2, kind)
                item.setToolTip(tip)
                if kind in ("race", "lap", "finish"):
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                item.setSizeHint(QSize(0, 27 if kind == "race" else 22))
                if kind == "race":
                    item.setBackground(self._timeline_list.palette().alternateBase())
                if kind == "roster":
                    item.setForeground(self._timeline_list.palette().link())
                self._timeline_list.addItem(item)
                if selected_key == (seconds, item.text()):
                    self._timeline_list.setCurrentItem(item)
            scrollbar.setValue(scroll_position)
            follow_points = sorted((seconds, row) for row, (seconds, *_) in enumerate(entries))
            self._timeline_follow_times = [seconds for seconds, _ in follow_points]
            self._timeline_follow_rows = [row for _, row in follow_points]
            self._rendered_timeline_entries = entries
            self._rendered_timeline_source = t.source
        if self._review_names_signature(self._selected_video_race) != self._rendered_names_signature:
            self._show_video_names(self._selected_video_race)
        self._update_review_hit()

    def _review_names_signature(self, race_index: int) -> tuple:
        source = self._timeline.source if self._timeline else None
        if not self._timeline or not 0 <= race_index < len(self._timeline.races):
            return (source, race_index)
        race = self._timeline.races[race_index]
        return (source, race_index, repr(race.placements),
                repr(race.placement_evidence), repr(race.preview_players))

    def _show_video_names(self, race_index: int) -> None:
        self._rendered_names_signature = self._review_names_signature(race_index)
        self._names_list.clear()
        if not self._timeline or not 0 <= race_index < len(self._timeline.races):
            self._names_group.setTitle("Detected results (OCR)")
            self._names_list.addItem("Select a race to inspect its names.")
            return
        self._selected_video_race = race_index
        race = self._timeline.races[race_index]
        self._names_group.setToolTip("Course-preview roster:\n" + "\n".join(race.preview_players)
                                     if race.preview_players else "No corroborated preview roster was available.")
        confirmed = sum(e.get("status") == "confirmed" for e in race.placement_evidence.values())
        self._names_group.setTitle(f"Race {race_index + 1} · results ({confirmed}/{len(race.placements)} corroborated)"
                                   if race.placement_evidence else f"Race {race_index + 1} · detected results (OCR)")
        for rank, name in race.placements:
            evidence = race.placement_evidence.get(str(rank))
            suffix = " [review]" if evidence and evidence.get("status") != "confirmed" else ""
            item = QListWidgetItem(f"{rank}. {name}{suffix}")
            # The supplied font also supplies private-use icons that system
            # fonts cannot display. Keep registration on the GUI thread.
            font_path = configured_font_path()
            if font_path and Path(font_path).is_file():
                if getattr(self, "_registered_game_font", None) != font_path:
                    font_id = QFontDatabase.addApplicationFont(font_path)
                    families = QFontDatabase.applicationFontFamilies(font_id)
                    self._game_font_family = families[0] if families else None
                    self._registered_game_font = font_path
                if self._game_font_family:
                    game_font = QFont(self._game_font_family)
                    game_font.setPixelSize(16)
                    item.setFont(game_font)
                    item.setSizeHint(QSize(0, 25))
            if evidence:
                session_match = evidence.get("session_match") or {}
                if "preview_races" in session_match:
                    session_note = (f"Matched across {session_match['preview_races']} race previews; "
                                    f"original result read: {evidence.get('raw_name', name)}\n")
                elif "result_races" in session_match:
                    session_note = (f"Matched across {session_match['result_races']} race results; "
                                    f"original result read: {evidence.get('raw_name', name)}\n")
                elif "highlighted_races" in session_match:
                    session_note = (f"Matched the highlighted player in "
                                    f"{session_match['highlighted_races']} races; "
                                    f"original result read: {evidence.get('raw_name', name)}\n")
                else:
                    session_note = ""
                item.setToolTip(
                    f"Read across {evidence.get('frames', 0)} frames.\n"
                    f"Identity agreement: {evidence.get('agreement', 0):.0%}.\n"
                    f"Spelling agreement: {evidence.get('spelling_agreement', 0):.0%}.\n"
                    + (f"Course preview: {evidence.get('preview_match') or 'no clear match'}\n"
                       if evidence.get('preview_checked') else "") +
                    ("A glyph is ambiguous; the original OCR spelling was retained.\n"
                     if evidence.get('glyph_review') else "") +
                    session_note +
                    "Agreement measures consistency between OCR reads, not guaranteed accuracy."
                )
            self._names_list.addItem(item)
        if not race.placements:
            self._names_list.addItem("No reliable name reads yet.")

    def _review_timeline_item(self, item: QListWidgetItem) -> None:
        self._review_follow_suspended_until = time.monotonic() + 5
        race_index = item.data(Qt.ItemDataRole.UserRole + 1)
        if race_index is not None:
            self._show_video_names(race_index)
        self._paused = True
        self._play_btn.setText("Play")
        seconds = item.data(Qt.ItemDataRole.UserRole)
        kind = item.data(Qt.ItemDataRole.UserRole + 2)
        if kind == "fall":
            seconds = max(0, seconds - .5)
        self._seek_video(seconds)
        if kind == "roster":
            QTimer.singleShot(0, lambda: self._timeline_list.scrollToItem(item, QListWidget.ScrollHint.PositionAtCenter)
                              if self._timeline_list.currentItem() is item else None)

    def _show_roster_evidence(self, item: QListWidgetItem | None) -> None:
        evidence = item.toolTip() if item and item.data(Qt.ItemDataRole.UserRole + 2) == "roster" else ""
        self._roster_evidence.setPlainText(evidence)
        self._roster_evidence.setVisible(bool(evidence) and self._review_mode_combo.currentText() == "Custom Room")

    def _follow_review_timeline(self, *, explicit_seek: bool = False) -> None:
        if (not self._timeline_follow_times or not self._timeline
                or self._review_mode_combo.currentText() != "Custom Room"):
            return
        if not explicit_seek and (
                time.monotonic() < self._review_follow_suspended_until
                or self._timeline_list.viewport().underMouse()
                or self._timeline_list.verticalScrollBar().isSliderDown()
                or self._names_list.viewport().underMouse()
                or self._names_list.verticalScrollBar().isSliderDown()):
            return
        index = bisect_right(self._timeline_follow_times, self._review_seconds) - 1
        if index < 0:
            if explicit_seek:
                self._timeline_list.setCurrentRow(-1)
                self._selected_video_race = -1
                self._show_video_names(-1)
            return
        item = self._timeline_list.item(self._timeline_follow_rows[index])
        if item is None:
            return
        if self._timeline_list.currentItem() is not item:
            self._timeline_list.setCurrentItem(item)
            self._timeline_list.scrollToItem(item)
        race_index = item.data(Qt.ItemDataRole.UserRole + 1)
        if race_index is not None and race_index != self._selected_video_race:
            self._show_video_names(race_index)

    def _on_mode_changed(self, _text: str = "") -> None:
        custom_room = self._mode_combo.currentText() == "Custom Room"
        self._match_panel.setEnabled(custom_room)
        for control in self._match_controls:
            control.setEnabled(custom_room)
        self._mode_status.setText(
            "Track room settings, race results, and match standings."
            if custom_room else
            "Video preview available. Analysis for this mode is not implemented yet."
        )
        self._update_state_label()

    def _on_review_mode_changed(self, _text: str = "") -> None:
        self._review_runner.invalidate()
        analyzing = (self._recording_library.batch_running or
                     (self._analysis_thread is not None and self._analysis_thread.isRunning()))
        custom_room = self._review_mode_combo.currentText() == "Custom Room"
        self._review_placements_btn.setEnabled(bool(self._timeline) and custom_room)
        self._review_table_btn.setEnabled(bool(self._timeline) and custom_room)
        if self._review_placements.isVisible():
            self._refresh_review_placements()
        self._refresh_visible_recording_table()
        self._update_review_position(self._last_frame)
        self._update_review_hit()
        self._analyze_btn.setEnabled(bool(self._capture.file_path) and custom_room and not analyzing)
        self._refresh_names_btn.setEnabled(bool(self._capture.file_path and self._timeline and self._timeline.races)
                                          and custom_room and not analyzing)
        if not custom_room:
            self._analysis_progress.hide()
            self._roster_evidence.hide()
            self._analysis_status.setText("Video preview available. Analysis for this mode is not implemented yet.")
        elif self._timeline:
            self._render_video_timeline()
            self._show_roster_evidence(self._timeline_list.currentItem())

    def _build_settings_panel(self) -> QGroupBox:
        group = QGroupBox("Match Settings")
        form = QFormLayout(group)
        form.setSpacing(8)

        self._cc_combo = QComboBox()
        self._cc_combo.addItems(["50cc", "100cc", "150cc"])
        self._cc_combo.setCurrentText("150cc")
        self._cc_combo.currentTextChanged.connect(self._on_settings_changed)
        form.addRow("Class:", self._cc_combo)

        self._teams_combo = QComboBox()
        self._teams_combo.addItems([
            "No Teams", "Two Teams", "Three Teams", "Four Teams",
        ])
        self._teams_combo.currentTextChanged.connect(self._on_settings_changed)
        form.addRow("Teams:", self._teams_combo)

        self._items_combo = QComboBox()
        self._items_combo.addItems([
            "Normal", "Frantic", "Custom Items", "Mushrooms Only",
        ])
        self._items_combo.currentTextChanged.connect(self._on_settings_changed)
        form.addRow("Items:", self._items_combo)

        self._com_combo = QComboBox()
        self._com_combo.addItems(["No COM", "Easy", "Normal", "Hard"])
        self._com_combo.setCurrentText("Normal")
        self._com_combo.currentTextChanged.connect(self._on_settings_changed)
        form.addRow("COM:", self._com_combo)

        self._race_count_spin = QSpinBox()
        self._race_count_spin.setRange(1, 48)
        self._race_count_spin.setValue(12)
        self._race_count_spin.valueChanged.connect(self._on_settings_changed)
        form.addRow("Race count:", self._race_count_spin)

        self._intermission_combo = QComboBox()
        self._intermission_combo.addItems(["10 seconds", "One minute"])
        self._intermission_combo.currentTextChanged.connect(
            self._on_settings_changed,
        )
        form.addRow("Intermission:", self._intermission_combo)

        self._settings_status = QLabel("Manual")
        self._settings_status.setStyleSheet(
            "QLabel { color: #888; font-style: italic; margin-top: 4px; }"
        )
        form.addRow("Source:", self._settings_status)

        # Push the UI values into the state machine on startup.
        self._push_settings_to_state_machine()

        return group

    def _build_api_settings_panel(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        ocr_group = QGroupBox("Local OCR")
        ocr_layout = QVBoxLayout(ocr_group)
        self._ocr_status = QLabel("Download the dark and color OCR checkpoints.")
        self._ocr_status.setWordWrap(True)
        ocr_layout.addWidget(self._ocr_status)
        self._ocr_setup_btn = QPushButton("Download OCR Checkpoints")
        self._ocr_setup_btn.clicked.connect(self._start_ocr_setup)
        ocr_layout.addWidget(self._ocr_setup_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(ocr_group)

        # --- API key group ---------------------------------------------------
        key_group = QGroupBox("Gemini API Key")
        key_layout = QVBoxLayout(key_group)
        key_layout.setSpacing(6)

        key_row = QHBoxLayout()
        self._api_key_edit = QLineEdit()
        self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key_edit.setPlaceholderText("Paste API key here")
        key_row.addWidget(self._api_key_edit, 1)

        self._eye_btn = QPushButton("👁")
        self._eye_btn.setFixedWidth(30)
        self._eye_btn.setCheckable(True)
        self._eye_btn.setToolTip("Show/hide API key")
        self._eye_btn.toggled.connect(self._on_toggle_key_visibility)
        key_row.addWidget(self._eye_btn)

        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self._on_save_api_key)
        key_row.addWidget(save_btn)

        verify_btn = QPushButton("Verify")
        verify_btn.clicked.connect(self._on_verify_api_key)
        key_row.addWidget(verify_btn)

        key_layout.addLayout(key_row)

        self._api_status_label = QLabel()
        self._api_status_label.setWordWrap(True)
        key_layout.addWidget(self._api_status_label)

        layout.addWidget(key_group)

        # --- Model group -----------------------------------------------------
        model_group = QGroupBox("Model")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(6)

        self._api_model_combo = QComboBox()
        self._api_model_combo.setEditable(True)
        self._api_model_combo.addItems(SUGGESTED_MODELS)
        self._api_model_combo.lineEdit().setPlaceholderText("e.g. gemma-4-31b-it")
        model_layout.addWidget(self._api_model_combo)

        model_hint = QLabel("Saved automatically when changed.")
        model_hint.setStyleSheet("QLabel { color: #888; font-style: italic; }")
        model_layout.addWidget(model_hint)

        layout.addWidget(model_group)

        # --- Discord webhook group ------------------------------------------
        webhook_group = QGroupBox("Discord Webhook")
        webhook_layout = QVBoxLayout(webhook_group)
        webhook_layout.setSpacing(6)

        webhook_row = QHBoxLayout()
        self._webhook_edit = QLineEdit()
        self._webhook_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._webhook_edit.setPlaceholderText("https://discord.com/api/webhooks/…")
        webhook_row.addWidget(self._webhook_edit, 1)

        self._webhook_eye_btn = QPushButton("👁")
        self._webhook_eye_btn.setFixedWidth(30)
        self._webhook_eye_btn.setCheckable(True)
        self._webhook_eye_btn.setToolTip("Show/hide webhook URL")
        self._webhook_eye_btn.toggled.connect(self._on_toggle_webhook_visibility)
        webhook_row.addWidget(self._webhook_eye_btn)

        webhook_save_btn = QPushButton("Save")
        webhook_save_btn.clicked.connect(self._on_save_webhook_url)
        webhook_row.addWidget(webhook_save_btn)

        self._webhook_ping_btn = QPushButton("Send Test")
        self._webhook_ping_btn.setToolTip(
            "Posts a test message to the webhook to confirm it works."
        )
        self._webhook_ping_btn.clicked.connect(self._on_ping_webhook)
        webhook_row.addWidget(self._webhook_ping_btn)

        webhook_layout.addLayout(webhook_row)

        self._webhook_status_label = QLabel()
        self._webhook_status_label.setWordWrap(True)
        webhook_layout.addWidget(self._webhook_status_label)

        stored_webhook = load_webhook_url()
        if stored_webhook:
            self._webhook_edit.setText(stored_webhook)
            self._set_webhook_status(True, "Webhook URL loaded from .env.")
        else:
            self._set_webhook_status(None, "No webhook URL set.")

        layout.addWidget(webhook_group)

        # --- Webhook events group -------------------------------------------
        events_group = QGroupBox("Webhook Events")
        events_layout = QVBoxLayout(events_group)
        events_layout.setSpacing(6)

        events_hint = QLabel(
            "Choose which events post to the webhook. "
            "Defaults to enabled for new events."
        )
        events_hint.setStyleSheet("QLabel { color: #888; font-style: italic; }")
        events_hint.setWordWrap(True)
        events_layout.addWidget(events_hint)

        self._event_match_start_check = QCheckBox("Match start")
        self._event_match_start_check.setToolTip(
            "Post an embed with the match rules (and settings screenshot) "
            "when a new match begins."
        )
        self._event_match_start_check.setChecked(
            load_event_enabled(EVENT_MATCH_START)
        )
        self._event_match_start_check.toggled.connect(
            self._on_event_match_start_toggled
        )
        events_layout.addWidget(self._event_match_start_check)

        self._event_race_results_check = QCheckBox("Race results (team mode only)")
        self._event_race_results_check.setToolTip(
            "Post a per-race embed with the winning team and per-team "
            "scores after each race. Only fires when the match is using a "
            "team mode and team scores can be computed from the results."
        )
        self._event_race_results_check.setChecked(
            load_event_enabled(EVENT_RACE_RESULTS)
        )
        self._event_race_results_check.toggled.connect(
            self._on_event_race_results_toggled
        )
        events_layout.addWidget(self._event_race_results_check)

        self._event_match_end_check = QCheckBox("Match end (results table)")
        self._event_match_end_check.setToolTip(
            "Post an embed with the winner and the generated results "
            "table image when a match completes."
        )
        self._event_match_end_check.setChecked(
            load_event_enabled(EVENT_MATCH_END)
        )
        self._event_match_end_check.toggled.connect(
            self._on_event_match_end_toggled
        )
        events_layout.addWidget(self._event_match_end_check)

        layout.addWidget(events_group)

        # --- Debug group -----------------------------------------------------
        debug_group = QGroupBox("Debug")
        debug_layout = QVBoxLayout(debug_group)
        debug_layout.setSpacing(6)

        self._debug_mode_check = QCheckBox("Enable debug mode")
        self._debug_mode_check.setToolTip(
            "Save extra Live View screenshots in the background, including voting, "
            "finish and rank screens, and frames around race results."
        )
        self._debug_mode_check.setChecked(self._state_machine.debug_mode)
        self._debug_mode_check.toggled.connect(self._on_debug_mode_toggled)
        debug_layout.addWidget(self._debug_mode_check)

        layout.addWidget(debug_group)

        font_group = QGroupBox("Game font (optional)")
        font_layout = QVBoxLayout(font_group)
        font_row = QHBoxLayout()
        self._game_font_label = QLabel()
        self._game_font_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        font_row.addWidget(self._game_font_label, 1)
        select_font = QPushButton("Select Font…")
        select_font.clicked.connect(self._choose_game_font)
        font_row.addWidget(select_font)
        clear_font = QPushButton("Clear")
        clear_font.clicked.connect(self._clear_game_font)
        font_row.addWidget(clear_font)
        font_layout.addLayout(font_row)
        self._game_font_status = QLabel("Checks names against every visible glyph in your local game font. Visually equivalent characters share an identity; ambiguous reads remain marked for review.")
        self._game_font_status.setWordWrap(True)
        font_layout.addWidget(self._game_font_status)
        layout.addWidget(font_group)
        self._refresh_game_font_label()

        layout.addStretch()

        # Load stored values and auto-verify if a key exists
        stored_key = load_api_key()
        stored_model = load_model()
        self._api_model_combo.setCurrentText(stored_model)
        # Hook up auto-save AFTER initial population so we don't write back on load.
        self._api_model_combo.currentTextChanged.connect(self._on_model_changed)
        if stored_key:
            self._api_key_edit.setText(stored_key)
            self._set_api_status(None, "Verifying API key...")
            self._run_verify(stored_key, stored_model)
        else:
            self._set_api_status(False, "No API key set. Gemini features are unavailable.")

        return widget

    def _refresh_game_font_label(self) -> None:
        path = configured_font_path()
        self._game_font_label.setText(Path(path).name if path else "No font selected")
        self._game_font_label.setToolTip(path)

    def _choose_game_font(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select game font", "", "Fonts (*.ttf *.otf);;All files (*)")
        if not path:
            return
        try:
            save_font_path(path)
        except (OSError, ValueError) as error:
            self._game_font_status.setText(f"Could not load font: {error}")
            return
        self._refresh_game_font_label()
        self._game_font_status.setText("Font selected. Use Refresh Names to update saved results.")

    def _clear_game_font(self) -> None:
        save_font_path("")
        self._refresh_game_font_label()
        self._game_font_status.setText("Game-font verification disabled.")

    def _set_api_status(self, ok: bool | None, message: str) -> None:
        """Update the status label. ok=True=green, ok=False=red, ok=None=grey."""
        if ok is True:
            color = "#4a4"
        elif ok is False:
            color = "#c44"
        else:
            color = "#888"
        self._api_status_label.setStyleSheet(f"QLabel {{ color: {color}; font-style: italic; }}")
        self._api_status_label.setText(message)

    def _on_save_api_key(self) -> None:
        key = self._api_key_edit.text().strip()
        if not key:
            self._set_api_status(False, "Cannot save an empty key.")
            return
        save_api_key(key)
        self._set_api_status(None, "API key saved. Use Verify Key to check it.")

    def _on_model_changed(self, model: str) -> None:
        model = model.strip()
        if model:
            save_model(model)

    def _on_debug_mode_toggled(self, checked: bool) -> None:
        save_debug_mode(checked)
        self._live_runner.command(self._state_machine.set_debug_mode, checked)
        self.statusBar().showMessage(
            f"Debug mode {'enabled' if checked else 'disabled'}", 2000,
        )
        logger.info("Debug mode %s", "enabled" if checked else "disabled")

    def _on_toggle_key_visibility(self, checked: bool) -> None:
        mode = QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        self._api_key_edit.setEchoMode(mode)

    def _set_webhook_status(self, ok: bool | None, message: str) -> None:
        """Update the webhook status label. ok=True=green, ok=False=red, ok=None=grey."""
        if ok is True:
            color = "#4a4"
        elif ok is False:
            color = "#c44"
        else:
            color = "#888"
        self._webhook_status_label.setStyleSheet(
            f"QLabel {{ color: {color}; font-style: italic; }}"
        )
        self._webhook_status_label.setText(message)

    def _on_save_webhook_url(self) -> None:
        url = self._webhook_edit.text().strip()
        if not url:
            save_webhook_url("")
            self._set_webhook_status(None, "Webhook URL cleared.")
            logger.info("Discord webhook URL cleared.")
            return
        save_webhook_url(url)
        self._set_webhook_status(True, "Webhook URL saved.")
        self.statusBar().showMessage("Discord webhook URL saved", 2000)
        logger.info("Discord webhook URL saved.")

    def _on_toggle_webhook_visibility(self, checked: bool) -> None:
        mode = QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        self._webhook_edit.setEchoMode(mode)

    def _on_event_match_start_toggled(self, checked: bool) -> None:
        save_event_enabled(EVENT_MATCH_START, checked)
        self.statusBar().showMessage(
            f"Match-start webhook {'enabled' if checked else 'disabled'}", 2000,
        )
        logger.info(
            "Discord webhook event MATCH_START %s",
            "enabled" if checked else "disabled",
        )

    def _on_event_race_results_toggled(self, checked: bool) -> None:
        save_event_enabled(EVENT_RACE_RESULTS, checked)
        self.statusBar().showMessage(
            f"Race-results webhook {'enabled' if checked else 'disabled'}", 2000,
        )
        logger.info(
            "Discord webhook event RACE_RESULTS %s",
            "enabled" if checked else "disabled",
        )

    def _on_event_match_end_toggled(self, checked: bool) -> None:
        save_event_enabled(EVENT_MATCH_END, checked)
        self.statusBar().showMessage(
            f"Match-end webhook {'enabled' if checked else 'disabled'}", 2000,
        )
        logger.info(
            "Discord webhook event MATCH_END %s",
            "enabled" if checked else "disabled",
        )

    def _on_ping_webhook(self) -> None:
        url = self._webhook_edit.text().strip()
        if not url:
            self._set_webhook_status(False, "No webhook URL entered.")
            return
        if hasattr(self, "_webhook_ping_thread") and self._webhook_ping_thread.isRunning():
            return
        self._set_webhook_status(None, "Sending test message…")
        self._webhook_ping_btn.setEnabled(False)
        self._webhook_ping_thread = _WebhookPingThread(url)
        self._webhook_ping_thread.finished.connect(self._on_ping_done)
        self._webhook_ping_thread.start()

    def _on_ping_done(self, ok: bool, message: str) -> None:
        self._webhook_ping_btn.setEnabled(True)
        if ok:
            self._set_webhook_status(True, "Test message delivered — check your Discord channel.")
            self.statusBar().showMessage("Discord webhook test sent", 2500)
            logger.info("Discord webhook test message delivered.")
        else:
            self._set_webhook_status(False, f"Test failed: {message}")
            logger.warning("Discord webhook test failed: %s", message)

    def _on_verify_api_key(self) -> None:
        key = self._api_key_edit.text().strip()
        model = self._api_model_combo.currentText().strip()
        if not key:
            self._set_api_status(False, "No API key entered.")
            return
        self._set_api_status(None, "Verifying...")
        self._run_verify(key, model)

    def _run_verify(self, key: str, model: str) -> None:
        if hasattr(self, "_verify_thread") and self._verify_thread.isRunning():
            return
        self._verify_thread = _VerifyThread(key, model)
        self._verify_thread.finished.connect(self._on_verify_done)
        self._verify_thread.start()

    def _on_verify_done(self, ok: bool, message: str) -> None:
        if ok:
            self._set_api_status(True, "API key verified successfully.")
            self._gemini_indicator.setStyleSheet("QLabel { color: #4a4; font-size: 16px; }")
            self._gemini_indicator.setToolTip("Gemini API: connected")
            logger.info("Gemini API key verified successfully.")
        else:
            self._set_api_status(False, f"Verification failed: {message}")
            self._gemini_indicator.setStyleSheet("QLabel { color: #c44; font-size: 16px; }")
            self._gemini_indicator.setToolTip(f"Gemini API: {message}")
            logger.warning("Gemini API key verification failed: %s", message)

    # ------------------------------------------------------------------
    # Settings ↔ state machine synchronisation
    # ------------------------------------------------------------------

    def _settings_from_ui(self) -> MatchSettings:
        """Build a ``MatchSettings`` from the current widget values."""
        return MatchSettings(
            cc_class=self._cc_combo.currentText(),
            teams=self._teams_combo.currentText(),
            items=self._items_combo.currentText(),
            com_difficulty=self._com_combo.currentText(),
            race_count=self._race_count_spin.value(),
            intermission=self._intermission_combo.currentText(),
        )

    def _load_settings_into_ui(self, settings: MatchSettings) -> None:
        """Update every widget to reflect *settings*, without triggering
        ``_on_settings_changed`` recursively."""
        for widget in (
            self._cc_combo, self._teams_combo, self._items_combo,
            self._com_combo, self._intermission_combo, self._race_count_spin,
        ):
            widget.blockSignals(True)

        self._cc_combo.setCurrentText(settings.cc_class)
        self._teams_combo.setCurrentText(settings.teams)
        self._items_combo.setCurrentText(settings.items)
        self._com_combo.setCurrentText(settings.com_difficulty)
        self._race_count_spin.setValue(settings.race_count)
        self._intermission_combo.setCurrentText(settings.intermission)

        for widget in (
            self._cc_combo, self._teams_combo, self._items_combo,
            self._com_combo, self._intermission_combo, self._race_count_spin,
        ):
            widget.blockSignals(False)

    def _push_settings_to_state_machine(self) -> None:
        settings = self._settings_from_ui()
        self._manual_live_settings = settings
        self._live_runner.command(setattr, self._state_machine, "match_settings", settings)

    def _on_settings_changed(self) -> None:
        """Called when the user edits any setting widget."""
        self._push_settings_to_state_machine()
        self._settings_status.setText("Manual")
        self.statusBar().showMessage("Match settings updated", 1500)
        self._settings_status.setStyleSheet(
            "QLabel { color: #888; font-style: italic; margin-top: 4px; }"
        )

    # ------------------------------------------------------------------
    # View switching
    # ------------------------------------------------------------------

    def _on_tab_changed(self, index: int) -> None:
        if self._main_tabs.widget(index) is self._live_view_tab and not self._sources_loaded:
            QTimer.singleShot(0, self._refresh_sources)
        if self._main_tabs.widget(index) is not self._video_review_tab:
            self._paused = True
            self._playback_clock = None
            self._play_btn.setText("Play")
        elif self._last_frame is not None:
            QTimer.singleShot(0, lambda: self._paint_frame(self._last_frame))
        if self._main_tabs.widget(index) is self._history_view:
            self._history_view.refresh()

    # ------------------------------------------------------------------
    # Source management
    # ------------------------------------------------------------------

    def _refresh_sources(self) -> None:
        self._sources_loaded = True
        selected = self._combo.currentIndex()
        previous = self._sources[selected] if 0 <= selected < len(self._sources) else None
        try:
            sources = enumerate_sources()
        except Exception:
            logger.exception("Could not list video sources")
            self.statusBar().showMessage("Could not list video sources. Click Refresh to retry.")
            return
        self._sources = sources

        def identity(source):
            return source.get("path") or (source["index"], source["label"])

        selected = next((index for index, source in enumerate(sources)
                         if previous is not None and identity(source) == identity(previous)), -1)

        self._combo.blockSignals(True)
        self._combo.clear()
        if self._sources:
            for src in self._sources:
                self._combo.addItem(src["label"], userData=src["index"])
            self._combo.setCurrentIndex(selected)
        else:
            self._combo.addItem("No sources found")
        self._combo.blockSignals(False)
        if selected < 0:
            self._live_open_future = None
            self._live_reader.release(self._live_capture)
            self._live_last_frame = None
            self._video_label.setText("Select a video source to start the preview.")
            self.statusBar().showMessage("Select a video source to start capture." if sources
                                         else "No video sources detected.")

    def _on_source_changed(self, combo_index: int) -> None:
        if combo_index < 0 or combo_index >= len(self._sources):
            return
        index = self._sources[combo_index]["index"]
        self._last_live_detection_at = float("-inf")
        self._live_runner.command(self._state_machine.reset)
        self._push_settings_to_state_machine()
        self._live_open_label = self._sources[combo_index]["label"]
        self._live_open_future = self._live_reader.open(self._live_capture, index)
        self._on_mode_changed()
        self.statusBar().showMessage(f"Opening {self._live_open_label}…")

    # ------------------------------------------------------------------
    # Frame update loop
    # ------------------------------------------------------------------

    @property
    def _review_seconds(self) -> float:
        return self._capture.position if self._review_display_seconds is None else self._review_display_seconds

    def _update_frame(self) -> None:
        if not self._capture.file_path or self._paused:
            return
        background_hud = (self._playback_clock is not None
                          and self._review_mode_combo.currentText() == "Custom Room")
        if background_hud:
            try:
                completed = self._review_runner.poll()
                if completed is not None:
                    self._show_review_frame(*completed)
            except Exception:
                self._review_playback_failed()
                return
            if not self._review_runner.available:
                return
        if self._capture.file_path and self._playback_clock is not None:
            started_at, started_position = self._playback_clock
            target = started_position + time.monotonic() - started_at
            if target >= self._capture.duration:
                self._review_runner.invalidate()
                self._paused = True
                self._playback_clock = None
                self._play_btn.setText("Play")
                return
            decode_tick = int(target * min(self._capture.fps, 30))
            if decode_tick == self._last_review_decode_tick:
                return
            if int(target * self._capture.fps) < self._capture.next_frame_index:
                return
            frame = self._capture.read_frame_at(target)
            self._last_review_decode_tick = decode_tick
        else:
            frame = self._capture.read_frame()
        if frame is None:
            if self._capture.file_path:
                self._paused = True
                self._play_btn.setText("Play")
            return

        if background_hud:
            try:
                self._review_runner.submit(frame, self._capture.position)
            except Exception:
                self._review_playback_failed()
        else:
            self._show_review_frame(frame, self._capture.position)

    def _review_playback_failed(self) -> None:
        logger.exception("Video Review HUD read failed")
        self._paused = True
        self._playback_clock = None
        self._play_btn.setText("Play")
        self._review_runner.close()
        self._review_runner = ReviewPlaybackRunner()
        self.statusBar().showMessage("Video playback stopped after a frame-reading error. Press Play to retry.")

    def _show_review_frame(self, frame, seconds, hud=None) -> None:
        self._review_display_seconds = seconds
        if self._capture.file_path:
            if not self._seek_slider.isSliderDown():
                self._seek_slider.setValue(round(seconds * 1000))
            self._video_time.setText(f"{timestamp(seconds)} / {timestamp(self._capture.duration)}")

        self._last_frame = frame
        if hud is None:
            self._update_review_position(frame)
        else:
            self._update_review_position(frame, hud=hud)
        self._update_review_hit()
        self._paint_frame(frame)
        self._follow_review_timeline()

    def _update_review_hit(self) -> None:
        self._review_hit.setText("Hit event: —")
        if self._review_mode_combo.currentText() != "Custom Room" or not self._timeline:
            return
        now = self._review_seconds
        nearby = [event for event in self._timeline.hit_events
                  if 0 <= now - event["seconds"] <= 1.5]
        if nearby:
            event = nearby[-1]
            label = "Fall off track" if event["kind"] == "fall" else "Player hit"
            self._review_hit.setText(f"Hit event: {label} · coins {event['before']} → {event['after']}")

    def _update_review_position(self, frame: np.ndarray | None, *, hud=None) -> None:
        rank = None
        coins = None
        laps = None
        item = None
        reserve = None
        if frame is not None and self._review_mode_combo.currentText() == "Custom Room":
            if hud is None:
                rank = self._position_reader.read(frame)
                coins = self._coin_reader.read(frame)
                laps = self._lap_reader.read(frame)
                item, reserve = self._item_reader.read_pair(frame)
            else:
                rank, coins, laps, item, reserve = hud
            if item == "empty" and coins is None:
                item = None
            if self._timeline:
                now = self._review_seconds
                for interval in self._timeline.item_spin_intervals:
                    if interval["start"] <= now <= interval["end"]:
                        if interval["slot"] == "main":
                            item = "spinning"
                        else:
                            reserve = "spinning"
        suffix = ("th" if rank is None or 10 <= rank % 100 <= 20
                  else {1: "st", 2: "nd", 3: "rd"}.get(rank % 10, "th"))
        value = f"{rank}{suffix}" if rank is not None else "—"
        self._review_position.setText(f"Race position: {value}")
        self._review_coins.setText(f"Coins: {coins if coins is not None else '—'}")
        self._review_laps.setText(f"Lap / checkpoint: {laps[0]}/{laps[1]}" if laps is not None
                                  else "Lap / checkpoint: —")
        def label(value):
            return ITEM_NAMES.get(value, "Spinning" if value == "spinning" else
                                  "Empty" if value == "empty" else "—")
        self._review_item.setText(f"Item: {label(item)} · Pocket: {label(reserve)}")

    def _update_live_frame(self) -> None:
        self._poll_live_tracking()
        try:
            frame = self._live_reader.read_frame(self._live_capture)
        except Exception:
            logger.exception("Live capture failed")
            self.statusBar().showMessage("Live capture failed. Select the source again to retry.", 5000)
            return
        if frame is None:
            return
        self._live_last_frame = frame
        self._frame_count += 1

        if self._state_machine.state in (
            GameState.WAITING_FOR_RACE_END,
            GameState.DETECTING_RACE_RANK,
            GameState.READING_RACE_RESULTS,
        ):
            detect_interval = _DETECT_FAST_N_FRAMES
        else:
            detect_interval = _DETECT_EVERY_N_FRAMES

        now = time.monotonic()
        if (self._mode_combo.currentText() == "Custom Room"
                and now - self._last_live_detection_at >= detect_interval / 30):
            if self._live_runner.submit_frame(frame):
                self._last_live_detection_at = now

        # Skip the expensive scale/paint when the history tab is showing —
        # but tick the history view so the live match timeline refreshes.
        if self._main_tabs.currentWidget() is self._history_view:
            self._history_view.tick()
            return

        # Convert BGR -> RGB then to QImage
        if self._main_tabs.currentWidget() is self._live_view_tab:
            self._paint_frame(frame, self._video_label)

    def _poll_live_tracking(self) -> None:
        if self._live_open_future is not None and self._live_open_future.done():
            try:
                opened = self._live_open_future.result()
                action = "Opened" if opened else "Failed to open"
                self.statusBar().showMessage(f"{action} {self._live_open_label}")
            except Exception:
                logger.exception("Opening live capture failed")
                self.statusBar().showMessage(f"Failed to open {self._live_open_label}")
            self._live_open_future = None
        for future in self._live_runner.completed():
            if future.cancelled():
                continue
            try:
                result = future.result()
                if future is self._manual_start_future:
                    message = ("Manual match started" if result else
                               "Manual match already in progress. Use Reset to start another.")
                    self.statusBar().showMessage(message, 3000)
                    self._manual_start_future = None
            except Exception:
                logger.exception("Live tracking failed")
                self.statusBar().showMessage("Live tracking failed. See the log for details.", 5000)
        settings = self._state_machine.match_settings
        if settings is not self._seen_live_settings:
            self._seen_live_settings = settings
            if settings is not None and settings is self._manual_live_settings:
                self._settings_status.setText("Manual")
                self._settings_status.setStyleSheet(
                    "QLabel { color: #888; font-style: italic; margin-top: 4px; }"
                )
            elif settings is not None:
                self._load_settings_into_ui(settings)
                self._settings_status.setText("Detected")
                self._settings_status.setStyleSheet(
                    "QLabel { color: #4a4; font-weight: bold; margin-top: 4px; }"
                )
        self._update_state_label()

    def _paint_frame(self, frame: np.ndarray, label: QLabel | None = None) -> None:
        label = label if label is not None else self._review_video_label
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image)

        # Scale to label size, keeping aspect ratio
        pixmap = pixmap.scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        label.setPixmap(pixmap)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "_last_frame", None) is not None:
            QTimer.singleShot(0, lambda: self._paint_frame(self._last_frame))
        if getattr(self, "_live_last_frame", None) is not None:
            QTimer.singleShot(0, lambda: self._paint_frame(self._live_last_frame, self._video_label))

    def _update_state_label(self) -> None:
        if hasattr(self, "_mode_combo"):
            self._mode_combo.setEnabled(not self._state_machine.is_match_active)
            if self._mode_combo.currentText() != "Custom Room":
                self._state_label.setText("PREVIEW ONLY")
                self._race_label.clear()
                return
        self._state_label.setText(self._state_machine.state.name)
        race = self._state_machine.current_race
        if race > 0:
            total = self._state_machine.match_settings.race_count if self._state_machine.match_settings else "?"
            self._race_label.setText(f"Race {race}/{total}")
        else:
            self._race_label.setText("")

    def _on_advance(self) -> None:
        self._live_runner.command(self._state_machine.advance)

    def _on_start_manual_match(self) -> None:
        # Push current UI settings into the state machine first so the
        # manual match captures whatever the user currently has selected.
        self._push_settings_to_state_machine()
        self._manual_start_future = self._live_runner.command(self._state_machine.start_manual_match)
        self.statusBar().showMessage("Starting manual match…", 2500)

    def _on_reset(self) -> None:
        self._live_runner.command(self._state_machine.reset)
        # Wipe detected settings — push the current UI values as manual.
        self._settings_status.setText("Manual")
        self._settings_status.setStyleSheet(
            "QLabel { color: #888; font-style: italic; margin-top: 4px; }"
        )
        self._push_settings_to_state_machine()

    def _on_capture(self) -> None:
        if self._live_last_frame is None:
            self.statusBar().showMessage("No frame to capture.")
            return
        out = Path(_CAPTURE_DIR)
        out.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".png"
        path = out / name
        cv2.imwrite(str(path), self._live_last_frame)
        self.statusBar().showMessage(f"Saved {path}")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        self._closing = True
        self._timer.stop()
        self._live_timer.stop()
        self._placements_timer.stop()
        self._live_placements.close()
        self._review_placements.close()
        self._recording_table.close()
        library_stopped = self._recording_library.shutdown()
        self._stop_video_analysis()
        self._live_runner.close()
        self._review_runner.close()
        self._capture.close()
        self._live_reader.close(self._live_capture)
        if self._ocr_install_thread is not None:
            self._ocr_install_thread.requestInterruption()
        if self._retired_analysis_threads or not library_stopped or self._ocr_install_thread is not None:
            # Let queued Qt completion signals release active analysis safely
            # instead of blocking event processing in QThread.wait().
            self.setEnabled(False)
            self.statusBar().showMessage("Closing… finishing background work.")
            event.ignore()
            return
        super().closeEvent(event)
