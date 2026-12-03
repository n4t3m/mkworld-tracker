"""Manage saved recording folders and analyze selected videos in sequence."""
from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path

from PySide6.QtCore import QSettings, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QListWidget, QPushButton, QProgressBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)

from mktracker.recording_library import (
    LibraryRecording, analysis_status, analyze_library_recording, discover_recordings, results_coverage,
)
from mktracker.recording_quality import RecordingQuality
from mktracker.video_result_recovery import saved_recording_quality
from mktracker.video_timeline import timestamp

logger = logging.getLogger(__name__)
_SETTINGS_KEY = "videoReview/recordingFolders"
_PATH_ROLE = Qt.ItemDataRole.UserRole


class _FolderScan(QThread):
    discovered = Signal(object, object)

    def __init__(self, folders: list[Path]) -> None:
        super().__init__()
        self.folders = folders

    def run(self) -> None:
        rows, unavailable = discover_recordings(self.folders, cancelled=self.isInterruptionRequested)
        if not self.isInterruptionRequested():
            self.discovered.emit(rows, unavailable)


class _BatchAnalysis(QThread):
    recording_status = Signal(object, str, str)
    recording_quality = Signal(object, object)
    progress = Signal(int, int)

    def __init__(self, paths: list[Path], *, force_retry: bool = False) -> None:
        super().__init__()
        self.paths = paths
        self.failures = 0
        self.processed = 0
        self.force_retry = force_retry

    def run(self) -> None:
        for path in self.paths:
            if self.isInterruptionRequested():
                break
            self.recording_status.emit(path, "Analyzing…", "")

            def update(timeline):
                status = ("Checking results and HUD data…" if timeline.complete else
                          f"Analyzing · {timestamp(timeline.analyzed_until)}")
                self.recording_status.emit(path, status, results_coverage(timeline))

            try:
                options = {"force_retry": True} if self.force_retry else {}
                timeline = analyze_library_recording(path, progress=update,
                                                     cancelled=self.isInterruptionRequested, **options)
                self.recording_status.emit(path, analysis_status(timeline), results_coverage(timeline))
                self.recording_quality.emit(path, saved_recording_quality(timeline))
            except Exception as exc:
                logger.warning("Batch analysis failed for %s", path, exc_info=True)
                self.failures += 1
                self.recording_status.emit(path, "Failed", str(exc))
            if not self.isInterruptionRequested():
                self.processed += 1
            self.progress.emit(self.processed, len(self.paths))


class RecordingLibraryDialog(QDialog):
    open_recording = Signal(str)
    open_race = Signal(str, int, float)
    batch_started = Signal()
    batch_finished = Signal()
    settled = Signal()

    def __init__(self, parent, *, can_analyze: Callable[[], bool], settings: QSettings | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Recording Library")
        self.resize(1000, 690)
        self._settings = settings if settings is not None else QSettings("MKWorld Tracker", "MKWorld Tracker")
        self._can_analyze = can_analyze
        self._scan: _FolderScan | None = None
        self._batch: _BatchAnalysis | None = None
        self._rows: dict[Path, QTreeWidgetItem] = {}
        self._quality: dict[Path, RecordingQuality] = {}
        self._shown_quality: tuple[Path, RecordingQuality] | None = None
        self._closing = False

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Recording folders"))
        self.folders = QListWidget()
        self.folders.setMaximumHeight(82)
        layout.addWidget(self.folders)
        for folder in self._settings.value(_SETTINGS_KEY, [], type=list):
            if isinstance(folder, str) and folder:
                self.folders.addItem(folder)

        folder_actions = QHBoxLayout()
        self.add_button = QPushButton("Add Folder…")
        self.add_button.clicked.connect(self._choose_folder)
        folder_actions.addWidget(self.add_button)
        self.remove_button = QPushButton("Remove Folder")
        self.remove_button.clicked.connect(self._remove_folder)
        folder_actions.addWidget(self.remove_button)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        folder_actions.addWidget(self.refresh_button)
        folder_actions.addStretch()
        layout.addLayout(folder_actions)

        self.recordings = QTreeWidget()
        self.recordings.setHeaderLabels(["Recording", "Analysis", "Race results", "Share status", "Folder"])
        self.recordings.setRootIsDecorated(False)
        self.recordings.setUniformRowHeights(True)
        self.recordings.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        header = self.recordings.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        for column, width in enumerate((224, 146, 108, 170)):
            header.resizeSection(column, width)
        self.recordings.itemSelectionChanged.connect(self._recording_selected)
        self.recordings.itemDoubleClicked.connect(self._open_selected)
        layout.addWidget(self.recordings, 3)
        self.folders.currentRowChanged.connect(self._update_controls)

        self.race_summary = QLabel("Select a recording to see its race checks.")
        self.race_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.race_summary.setWordWrap(True)
        layout.addWidget(self.race_summary)
        self.races = QTreeWidget()
        self.races.setHeaderLabels(["Race", "Result board", "Teams", "Player identities", "Retry"])
        self.races.setRootIsDecorated(False)
        self.races.setUniformRowHeights(True)
        self.races.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in enumerate((130, 145, 145, 95), start=1):
            self.races.header().resizeSection(column, width)
        self.races.itemSelectionChanged.connect(self._update_controls)
        self.races.itemDoubleClicked.connect(self._open_selected_race)
        layout.addWidget(self.races, 2)

        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.batch_progress = QProgressBar()
        self.batch_progress.hide()
        layout.addWidget(self.batch_progress)

        actions = QHBoxLayout()
        self.open_button = QPushButton("Open Selected")
        self.open_button.clicked.connect(self._open_selected)
        actions.addWidget(self.open_button)
        self.open_race_button = QPushButton("Open Race")
        self.open_race_button.clicked.connect(self._open_selected_race)
        actions.addWidget(self.open_race_button)
        self.analyze_button = QPushButton("Analyze Selected")
        self.analyze_button.clicked.connect(lambda: self._analyze_selected())
        actions.addWidget(self.analyze_button)
        self.retry_button = QPushButton("Retry Gaps")
        self.retry_button.clicked.connect(lambda: self._analyze_selected(force_retry=True))
        actions.addWidget(self.retry_button)
        self.cancel_button = QPushButton("Stop Batch")
        self.cancel_button.clicked.connect(self._stop_batch)
        actions.addWidget(self.cancel_button)
        actions.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        actions.addWidget(close_button)
        layout.addLayout(actions)
        self._update_controls()

    @property
    def batch_running(self) -> bool:
        return self._batch is not None

    def _update_controls(self) -> None:
        idle = self._scan is None and self._batch is None and not self._closing
        selected = len(self.recordings.selectedItems())
        self.open_button.setEnabled(selected == 1 and not self._closing)
        self.open_race_button.setEnabled(bool(self.races.selectedItems()) and not self._closing)
        self.analyze_button.setEnabled(idle and selected > 0)
        self.retry_button.setEnabled(idle and any(self._has_gaps(path) for path in self._selected_paths()))
        self.add_button.setEnabled(idle)
        self.remove_button.setEnabled(idle and self.folders.currentRow() >= 0)
        self.refresh_button.setEnabled(idle)
        self.cancel_button.setEnabled(self._batch is not None and not self._batch.isInterruptionRequested())

    def _folder_paths(self) -> list[Path]:
        return [Path(self.folders.item(index).text()) for index in range(self.folders.count())]

    def _save_folders(self, folders: list[Path]) -> bool:
        self._settings.setValue(_SETTINGS_KEY, [str(folder) for folder in folders])
        self._settings.sync()
        if self._settings.status() != QSettings.Status.NoError:
            self.status.setText("Could not save recording folders.")
            return False
        self.folders.clear()
        self.folders.addItems([str(folder) for folder in folders])
        return True

    def _choose_folder(self) -> None:
        selected = self.folders.currentItem()
        folder = QFileDialog.getExistingDirectory(self, "Add recording folder", selected.text() if selected else "")
        if folder:
            self.add_folder(Path(folder))

    def add_folder(self, folder: Path) -> None:
        try:
            folder = folder.resolve(strict=True)
            if not folder.is_dir():
                raise NotADirectoryError(str(folder))
        except (OSError, RuntimeError):
            self.status.setText(f"Could not open folder: {folder}")
            return
        folders = self._folder_paths()
        if folder in folders:
            self.status.setText(f"Folder is already saved: {folder}")
        elif self._save_folders([*folders, folder]):
            self.refresh()

    def _remove_folder(self) -> None:
        row = self.folders.currentRow()
        if row >= 0:
            folders = self._folder_paths()
            if self._save_folders(folders[:row] + folders[row + 1:]):
                self.refresh()

    def refresh(self) -> None:
        if self._scan is not None or self._batch is not None or self._closing:
            return
        self.batch_progress.hide()
        self.status.setText("Looking for recordings…")
        self._scan = _FolderScan(self._folder_paths())
        self._scan.discovered.connect(self._show_recordings)
        self._scan.finished.connect(self._scan_finished)
        self._update_controls()
        self._scan.start()

    def _show_recordings(self, recordings: list[LibraryRecording], unavailable: list[Path]) -> None:
        selected = {item.data(0, _PATH_ROLE) for item in self.recordings.selectedItems()}
        self.recordings.clear()
        self._rows.clear()
        self._quality.clear()
        for recording in recordings:
            path = recording.path
            item = QTreeWidgetItem([path.name, recording.status, recording.results,
                                    recording.quality.status, str(path.parent)])
            item.setData(0, _PATH_ROLE, str(path))
            item.setToolTip(0, str(path))
            item.setToolTip(4, str(path.parent))
            item.setToolTip(3, " ".join(filter(None, (recording.quality.points_note, recording.quality.count_note,
                                                     recording.quality.score_note))))
            self._quality[path] = recording.quality
            self.recordings.addTopLevelItem(item)
            item.setSelected(str(path) in selected)
            self._rows[path] = item
        if self.folders.count():
            self.status.setText(f"{len(recordings)} recordings found."
                                + (f" Could not read {len(unavailable)} paths." if unavailable else ""))
        else:
            self.status.setText("Add a folder to find your recordings.")
        self.status.setToolTip("\n".join(str(path) for path in unavailable))
        self._recording_selected()

    def _scan_finished(self) -> None:
        self._scan.deleteLater()
        self._scan = None
        self._update_controls()
        if self._closing:
            self.settled.emit()

    def _open_selected(self) -> None:
        selected = self.recordings.selectedItems()
        if len(selected) == 1:
            self.open_recording.emit(selected[0].data(0, _PATH_ROLE))
            self.hide()

    def _selected_paths(self) -> list[Path]:
        return [Path(item.data(0, _PATH_ROLE)) for item in self.recordings.selectedItems()]

    def _has_gaps(self, path: Path) -> bool:
        quality = self._quality.get(path)
        return bool(quality and quality.complete and
                    (quality.points_incomplete or quality.count_note or (quality.score_note and not quality.verified_final)
                     or any(not race.ready for race in quality.races)))

    def _recording_selected(self) -> None:
        paths = self._selected_paths()
        quality = self._quality.get(paths[0]) if len(paths) == 1 else None
        current = (paths[0], quality) if quality is not None else None
        if current != self._shown_quality:
            self._shown_quality = current
            self.races.clear()
            if current:
                path, quality = current
                notes = " ".join(filter(None, (quality.points_note, quality.count_note, quality.score_note)))
                self.race_summary.setText(f"{path.name} · {quality.status}" + (f"\n{notes}" if notes else ""))
                first_issue = None
                for race in quality.races:
                    retry = "—" if race.ready else "Tried" if race.attempted else "Pending"
                    item = QTreeWidgetItem([f"{race.number}. {race.course} · {timestamp(race.seconds)}",
                                            race.board, race.teams, race.identities, retry])
                    item.setData(0, _PATH_ROLE, (str(path), race.number, race.seconds))
                    for column, ranks in ((1, race.missing_ranks), (2, race.missing_colors),
                                          (3, race.unresolved_ranks)):
                        if ranks:
                            item.setToolTip(column, "Ranks " + ", ".join(map(str, ranks)))
                    self.races.addTopLevelItem(item)
                    if not race.ready and first_issue is None:
                        first_issue = item
                if quality.score_note and quality.score_seconds is not None and quality.races:
                    item = QTreeWidgetItem([f"Game score panel · {timestamp(quality.score_seconds)}",
                                            "Score differs", "", "", "—"])
                    item.setToolTip(1, quality.score_note)
                    item.setData(0, _PATH_ROLE, (str(path), quality.races[-1].number, quality.score_seconds))
                    self.races.addTopLevelItem(item)
                    if first_issue is None:
                        first_issue = item
                if first_issue is not None:
                    self.races.setCurrentItem(first_issue)
                    self.races.scrollToItem(first_issue)
            else:
                self.race_summary.setText("Select a recording to see its race checks.")
        self._update_controls()

    def _open_selected_race(self) -> None:
        selected = self.races.selectedItems()
        if selected:
            self.open_race.emit(*selected[0].data(0, _PATH_ROLE))
            self.hide()

    def _analyze_selected(self, *, force_retry: bool = False) -> None:
        if self._batch is not None or self._scan is not None or self._closing:
            return
        if not self._can_analyze():
            self.status.setText("Wait for the current Video Review analysis to finish before starting a batch.")
            return
        paths = [Path(self.recordings.topLevelItem(index).data(0, _PATH_ROLE))
                 for index in range(self.recordings.topLevelItemCount())
                 if self.recordings.topLevelItem(index).isSelected()]
        if force_retry:
            paths = [path for path in paths if self._has_gaps(path)]
        if not paths:
            return
        self._batch = _BatchAnalysis(paths, force_retry=force_retry)
        self._batch.recording_status.connect(self._recording_status)
        self._batch.recording_quality.connect(self._recording_quality)
        self._batch.progress.connect(self._batch_progress)
        self._batch.finished.connect(self._batch_finished)
        for path in paths:
            self._rows[path].setText(1, "Queued")
        self.status.setText("Analyzing selected recordings…")
        self.batch_progress.setRange(0, len(paths))
        self.batch_progress.setValue(0)
        self.batch_progress.show()
        self._update_controls()
        self.batch_started.emit()
        self._batch.start()

    def _recording_status(self, path: Path, status: str, detail: str) -> None:
        item = self._rows[path]
        item.setText(1, status)
        item.setToolTip(1, detail if status == "Failed" else "")
        if detail and status != "Failed":
            item.setText(2, detail)

    def _recording_quality(self, path: Path, quality: RecordingQuality) -> None:
        self._quality[path] = quality
        self._rows[path].setText(3, quality.status)
        self._rows[path].setToolTip(3, " ".join(filter(None, (quality.points_note, quality.count_note, quality.score_note))))
        self._recording_selected()

    def _batch_progress(self, count: int, total: int) -> None:
        self.batch_progress.setValue(count)
        self.batch_progress.setFormat(f"{count}/{total} recordings processed")

    def _stop_batch(self) -> None:
        if self._batch is not None:
            self._batch.requestInterruption()
            self.status.setText("Stopping batch analysis…")
            self._update_controls()

    def _batch_finished(self) -> None:
        batch = self._batch
        self._batch = None
        self._update_controls()
        for path in batch.paths:
            item = self._rows[path]
            if item.text(1) == "Queued":
                item.setText(1, "Not run")
        outcome = "Batch stopped" if batch.processed < len(batch.paths) else "Batch finished"
        self.status.setText(f"{outcome}. {batch.processed}/{len(batch.paths)} processed, {batch.failures} failed.")
        batch.deleteLater()
        self.batch_finished.emit()
        if self._closing:
            self.settled.emit()

    def shutdown(self) -> bool:
        """Ask workers to stop and report whether the window can close."""
        self._closing = True
        self.hide()
        if self._scan is not None:
            self._scan.requestInterruption()
        self._stop_batch()
        return self._scan is None and self._batch is None
