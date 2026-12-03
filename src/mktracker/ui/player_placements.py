"""Player placement matrix shared by live matches and Video Review."""
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)
from mktracker.team_scoring import TEAM_COLOR_ORDER
from mktracker.team_tags import TEAM_TAG_MAX_LENGTH, load_team_tags, save_team_tags
from mktracker.match_record import MatchRecord
from mktracker.results_table import (
    corrected_match_record, final_team_scores, live_match_placements, match_team_tags,
)

from mktracker.player_placements import (
    PlacementRace, change_player_name, load_player_corrections, placement_players,
    save_player_corrections,
)


class PlayerPlacementsDialog(QDialog):
    correctionsChanged = Signal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Player Placements")
        self.resize(1150, 620)
        self._path: Path | None = None
        self._races: list[PlacementRace] = []
        self._live_record: MatchRecord | None = None
        self._corrections = {}
        self._read_error = ""
        self._players = []
        self._editing = False
        self._team_rule = ""

        layout = QVBoxLayout(self)
        self.context = QLabel()
        self.context.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.context)
        self.score_summary = QLabel()
        self.score_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.score_summary.setWordWrap(True)
        self.score_summary.hide()
        layout.addWidget(self.score_summary)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Player", "Total points"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setDefaultSectionSize(66)
        self.table.setColumnWidth(0, 225)
        self.table.setColumnWidth(1, 88)
        self.table.itemSelectionChanged.connect(self._update_edit_button)
        self.table.cellDoubleClicked.connect(self._edit_name_cell)
        layout.addWidget(self.table, 1)

        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        actions = QHBoxLayout()
        self.rename = QPushButton("Edit Name…")
        self.rename.setEnabled(False)
        self.rename.clicked.connect(self._edit_name)
        actions.addWidget(self.rename)
        self.rename_teams = QPushButton("Edit Team Tags…")
        self.rename_teams.hide()
        self.rename_teams.clicked.connect(self._edit_team_tags)
        actions.addWidget(self.rename_teams)
        actions.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        actions.addWidget(close)
        layout.addLayout(actions)

    def set_session(
        self, path: Path | None, caption: str, races: list[PlacementRace], *,
        team_rule: str = "", live_record: MatchRecord | None = None,
    ) -> None:
        new_session = path != self._path
        self._team_rule = team_rule
        self.context.setText(caption)
        if new_session or live_record is not None:
            self._corrections = {}
            self._read_error = ""
            if path is not None:
                try:
                    self._corrections = load_player_corrections(path)
                except (OSError, ValueError) as exc:
                    self._read_error = str(exc)
        live_changed = live_record != self._live_record
        self._live_record = live_record
        if new_session or live_changed or live_record is not None or races != self._races:
            self._path, self._races = path, races
            self._render(None if new_session else self._selected_identity())
        else:
            self._update_hint()
        self._update_edit_button()

    def _selected_identity(self) -> str | None:
        row = self.table.currentRow()
        return self._players[row].identity if 0 <= row < len(self._players) else None

    def _update_edit_button(self) -> None:
        row = self.table.currentRow()
        self.rename.setEnabled(bool(self._path and not self._read_error and not self._editing
                                    and 0 <= row < len(self._players)
                                    and not self._players[row].uncertain))
        self.rename_teams.setVisible(bool(self._path and self._team_rule in TEAM_COLOR_ORDER))
        self.rename_teams.setEnabled(not self._editing)

    def _update_hint(self) -> None:
        if self._read_error:
            self.hint.setText(f"Name corrections are unavailable. {self._read_error}")
        elif not self._players:
            self.hint.setText("Player names and placements appear as race results are read.")
        else:
            self.hint.setText("Select a player to edit their name. DC? means a possible disconnect or departure. "
                              "≈ marks an inferred name match. Points use verified race results.")

    def _render(self, selected: str | None) -> None:
        summary = []
        if self._live_record is not None:
            directory = self._path.parent if self._path is not None else None
            team_tags = match_team_tags(self._live_record, directory)
            view = live_match_placements(self._live_record, self._corrections, team_tags=team_tags)
            self._races, self._players = view.races, view.players
            scoring_sizes = view.scoring_sizes
            for heading, scores in (
                ("Recorded team points", view.team_scores),
                ("Official game score", final_team_scores(
                    corrected_match_record(self._live_record, directory, team_tags=team_tags))),
            ):
                if scores:
                    summary.append(f"{heading} · " + " · ".join(f"{name} {score} pts" for name, score in scores))
        else:
            self._players = placement_players(self._races, self._corrections)
            scoring_sizes = {race.number: race.expected for race in self._races if race.complete}
        self.score_summary.setText("\n".join(summary))
        self.score_summary.setVisible(bool(summary))
        table = self.table
        scroll = table.horizontalScrollBar().value(), table.verticalScrollBar().value()
        table.blockSignals(True)
        table.clearContents()
        table.setColumnCount(len(self._races) + 2)
        table.setRowCount(len(self._players))
        table.selectionModel().clear()
        table.setHorizontalHeaderLabels(["Player", "Total points", *(f"Race {race.number}" for race in self._races)])
        table.horizontalHeaderItem(1).setToolTip(
            f"Points from verified results. {len(scoring_sizes)} of {len(self._races)} races can be scored.")
        for column, race in enumerate(self._races, 2):
            table.horizontalHeaderItem(column).setToolTip(race.course)
        for row, player in enumerate(self._players):
            name = QTableWidgetItem(player.name)
            if player.uncertain:
                name.setToolTip("This name matches more than one result on this board. The identity is uncertain.")
            table.setItem(row, 0, name)
            points = player.scored_points(scoring_sizes)
            total = QTableWidgetItem(str(sum(points)) if points else "—")
            total.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            total.setToolTip(f"Points from {len(points)} of {len(self._races)} races." if points else
                             "This player has no placements on a complete results board yet.")
            table.setItem(row, 1, total)
            for column, race in enumerate(self._races, 2):
                placement = player.results.get(race.number)
                if placement and self._team_rule in TEAM_COLOR_ORDER and race.number not in scoring_sizes:
                    cell = QTableWidgetItem("—")
                    cell.setToolTip("Waiting for the race result to be verified.")
                elif placement and placement.disconnected:
                    cell = QTableWidgetItem(f"{placement.rank} (DC)")
                    cell.setToolTip("Confirmed disconnect. Awarded 1 point on the 12-player scale.")
                elif placement:
                    inferred = race.number in player.inferred_races
                    cell = QTableWidgetItem(f"{placement.rank} ≈" if inferred else str(placement.rank))
                    reading = f"Scoreboard read {placement.original or placement.name}"
                    if inferred:
                        reading += f"\nLikely name match to {player.name}"
                    cell.setToolTip(reading)
                elif player.possible_disconnect(race):
                    cell = QTableWidgetItem("DC?")
                    cell.setToolTip("A complete results board did not include this player. They may have disconnected or left.")
                else:
                    cell = QTableWidgetItem("—")
                    cell.setToolTip("Multiple results could belong to this identity." if race.number in player.ambiguous_races
                                    else "No placement available for this race.")
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row, column, cell)
            if player.identity == selected:
                table.setCurrentCell(row, 0)
        table.blockSignals(False)
        table.horizontalScrollBar().setValue(scroll[0])
        table.verticalScrollBar().setValue(scroll[1])
        self._update_hint()
        self._update_edit_button()

    def _edit_name_cell(self, _row: int, column: int) -> None:
        if column == 0:
            self._edit_name()

    def _edit_team_tags(self) -> None:
        path, rule = self._path, self._team_rule
        colors = TEAM_COLOR_ORDER.get(rule)
        if path is None or not colors or self._editing:
            return
        self._editing = True
        self._update_edit_button()
        try:
            tags = load_team_tags(path.parent, rule)
            dialog = QDialog(self)
            dialog.setWindowTitle("Edit Team Tags")
            layout = QFormLayout(dialog)
            layout.addRow(QLabel("Leave a tag blank to use the detected team label."))
            fields = {}
            for color in colors:
                field = QLineEdit(tags.get(color, ""))
                field.setPlaceholderText("Automatic")
                field.setMaxLength(TEAM_TAG_MAX_LENGTH)
                layout.addRow(color.title(), field)
                fields[color] = field
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)

            def save() -> None:
                if (path, rule) != (self._path, self._team_rule):
                    dialog.reject()
                    return
                try:
                    save_team_tags(path.parent, rule, {color: field.text() for color, field in fields.items()})
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(dialog, "Team Tag Override Failed", str(exc))
                    return
                dialog.accept()
                if self._live_record is not None:
                    self._render(self._selected_identity())
                self.correctionsChanged.emit(path)

            buttons.accepted.connect(save)
            buttons.rejected.connect(dialog.reject)
            layout.addRow(buttons)
            dialog.exec()
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Team Tags Unavailable", str(exc))
        finally:
            self._editing = False
            self._update_edit_button()

    def _edit_name(self) -> None:
        if not self.rename.isEnabled():
            return
        player = self._players[self.table.currentRow()]
        path = self._path
        self._editing = True
        self._update_edit_button()
        try:
            name, accepted = QInputDialog.getText(self, "Edit Player Name", "Player name", text=player.name)
            if not accepted or name.strip() == player.name or path != self._path:
                return
            updated, overlap = change_player_name(self._players, self._corrections, player.identity, name)
            if overlap:
                response = QMessageBox.question(self, "Combine Player Rows",
                                                f"Show both players’ results under {overlap}?",
                                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                                QMessageBox.StandardButton.No)
                if response != QMessageBox.StandardButton.Yes or path != self._path:
                    return
                updated, _ = change_player_name(self._players, self._corrections, player.identity, name, combine=True)
            save_player_corrections(path, updated)
            self._corrections = updated
            self._render(player.identity)
            self.correctionsChanged.emit(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Name Correction Failed", str(exc))
        finally:
            self._editing = False
            self._update_edit_button()
