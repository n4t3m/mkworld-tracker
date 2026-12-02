"""Held-out real HUD crops and conservative item-use transitions."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from mktracker.detection.hud_items import HudItemReader, ITEM_NAMES
from mktracker.detection.item_events import classify_item_held, classify_item_usages, classify_spinning
from mktracker.hit_scan import classify_events
from mktracker.ui.main_window import MainWindow


FIXTURES = Path(__file__).parent / "fixtures" / "hud_items"
LABELS = json.loads((FIXTURES / "labels.json").read_text())


@pytest.mark.parametrize("case", LABELS, ids=lambda case: case["file"])
def test_held_out_item_hud(case):
    crop = cv2.imread(str(FIXTURES / case["file"]))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:crop.shape[0], :crop.shape[1]] = crop
    assert HudItemReader().read(frame) == case["item"]


@pytest.mark.parametrize("case", LABELS, ids=lambda case: case["file"])
@pytest.mark.parametrize("padding", [(0, 0, 160, 40), (90, 10, 0, 0), (37, 83, 71, 23)])
def test_item_hud_with_capture_padding(case, padding):
    crop = cv2.imread(str(FIXTURES / case["file"]))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:crop.shape[0], :crop.shape[1]] = crop
    frame = cv2.copyMakeBorder(frame, *padding, cv2.BORDER_CONSTANT)
    # A fresh reader also covers direct seeks without a previous HUD anchor.
    assert HudItemReader().read(frame) == case["item"]


def test_direct_seeks_between_same_size_sources_revalidate_item_layout():
    reader = HudItemReader()

    def frame_for(name, x, y):
        crop = cv2.imread(str(FIXTURES / name))
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
        return frame

    assert reader.read_pair(frame_for("7k6Q_125.png", 160, 20))[0] == "mushroom"
    assert reader.read_pair(frame_for("Lqli_1872.png", 40, 80))[0] == "coin"
    assert reader.read_pair(np.zeros((1080, 1920, 3), np.uint8)) == (None, None)
    assert reader.read_pair(frame_for("7k6Q_125.png", 80, 50))[0] == "mushroom"


def test_all_decoded_item_icons_are_readable_in_both_slots():
    icons = Path(__file__).parents[1] / "src/mktracker/detection/item_icons"
    food = Path(__file__).parents[1] / "src/mktracker/detection/item_food_icons"
    numbered = sorted(icons.glob("*.png"))
    food_variants = sorted(food.glob("*.png"))
    assert {path.stem.split("_", 1)[0] for path in numbered} == {
        "000", "001", "002", "003", "004", "005", "006", "007", "008", "009",
        "010", "011", "013", "014", "016", "022", "025", "026", "027", "028",
        "031", "032", "034", "038", "039", "040", "041", "100", "101", "102", "103",
    }
    assert len(food_variants) == 63
    assert {path.stem.split("_", 1)[1] for path in numbered} | {"dash_food"} == set(ITEM_NAMES)
    base = cv2.imread(str(FIXTURES / "7k6Q_2035.png"))
    reader = HudItemReader()
    for slot in ("main", "reserve"):
        size, dx, dy, sx, sy, width = ((188, -14, -22, 235, 60, 165) if slot == "main"
                                       else (108, -3, -6, 100, 50, 105))
        for path in numbered + food_variants:
            frame = np.zeros((1080, 1920, 3), np.uint8)
            frame[:base.shape[0], :base.shape[1]] = base
            icon = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            scaled = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
            x0, y0 = max(dx, 0), max(dy, 0)
            x1, y1 = min(dx + size, width), min(dy + size, width)
            patch = frame[sy+y0:sy+y1, sx+x0:sx+x1]
            overlay = scaled[y0-dy:y1-dy, x0-dx:x1-dx]
            alpha = overlay[:, :, 3:4].astype(np.float32) / 255
            patch[:] = np.clip(patch * (1-alpha) + overlay[:, :, :3] * alpha, 0, 255)
            expected = ("dash_food" if path.parent == food else path.stem.split("_", 1)[1])
            actual = reader.read(frame) if slot == "main" else reader.read_secondary(frame)
            assert actual == expected, (slot, path.name, actual)


def test_hidden_and_unsupported_frames_do_not_retain_item():
    reader = HudItemReader()
    crop = cv2.imread(str(FIXTURES / "7k6Q_125.png"))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:crop.shape[0], :crop.shape[1]] = crop
    assert reader.read(frame) == "mushroom"
    assert reader.read(np.zeros_like(frame)) is None
    crop = cv2.imread(str(FIXTURES / "jYHt_0.png"))
    frame[:crop.shape[0], :crop.shape[1]] = crop
    assert reader.read(frame) is None


def test_reserve_item_and_unresolved_question_block():
    reader = HudItemReader()
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for file, expected in (("7k6Q_125.png", "triple_mushroom"),
                           ("7k6Q_65.png", "spinning"),
                           ("7k6Q_352.png", "bullet_bill"),
                           ("7k6Q_1044.png", "feather"),
                           ("7k6Q_1340.png", "kamek"),
                           ("7k6Q_1500.png", "coin")):
        crop = cv2.imread(str(FIXTURES / file))
        frame[:crop.shape[0], :crop.shape[1]] = crop
        assert reader.read_secondary(frame) == expected


def test_held_item_intervals_follow_shell_count_without_use_claims():
    samples = [(0., "triple_green_shell", "mushroom"),
               (.25, "triple_green_shell", "mushroom"),
               (.5, None, "mushroom"),
               (.75, "double_green_shell", "mushroom"),
               (1., "double_green_shell", "mushroom"),
               (1.25, None, None),
               (1.5, "green_shell", "mushroom"),
               (1.75, "green_shell", "mushroom")]
    assert classify_item_held(samples) == [
        dict(start=0., end=.25, slot="main", item="triple_green_shell"),
        dict(start=0., end=1.75, slot="reserve", item="mushroom"),
        dict(start=.75, end=1., slot="main", item="double_green_shell"),
        dict(start=1.5, end=1.75, slot="main", item="green_shell"),
    ]


def test_stack_uses_and_sustained_vacant_slot():
    samples = [(i * .25, item) for i, item in enumerate(
        ["triple_mushroom"] * 2 + ["double_mushroom"] * 2 +
        ["mushroom"] * 2 + ["empty"] * 4)]
    assert classify_item_usages(samples, []) == [
        dict(seconds=.5, item="mushroom", uses=1, cue="stack_decrease"),
        dict(seconds=1., item="mushroom", uses=1, cue="stack_decrease"),
        dict(seconds=1.5, item="mushroom", uses=1, cue="left_slot"),
    ]
    no_coin_hud = [(i * .5, None) for i in range(6)]
    assert all(event["cue"] != "left_slot" for event in
               classify_item_usages(samples, [], coin_samples=no_coin_hud))


def test_roulette_and_hit_do_not_become_uses():
    roulette = [(0, "mushroom"), (.25, "mushroom"),
                (.5, "empty"), (.75, "triple_red_shell"),
                (1., "triple_red_shell")]
    assert classify_item_usages(roulette, []) == []
    stack = [(0, "triple_mushroom"), (.25, "triple_mushroom"),
             (.5, "double_mushroom"), (.75, "double_mushroom")]
    assert classify_item_usages(stack, [dict(seconds=.6)]) == []


def test_reserve_promotion_confirms_a_single_item_use():
    samples = [(0, "mushroom", "triple_mushroom"),
               (.25, "mushroom", "triple_mushroom"),
               (.5, "triple_mushroom", None),
               (.75, "triple_mushroom", None)]
    assert classify_item_usages(samples, []) == [
        dict(seconds=.5, item="mushroom", uses=1, cue="reserve_promoted")]
    assert classify_item_usages(samples, [], [dict(start=.1, end=.8)]) == []


SPIN_TRACES = json.loads((FIXTURES / "spinning_traces.json").read_text())


@pytest.mark.parametrize("case", SPIN_TRACES,
                         ids=lambda case: f"{case['source'][:4]}-{case['start']}")
def test_real_roulette_and_flashing_item_traces(case):
    intervals = classify_spinning(case["changes"], case["coins"])
    if case["expected_slot"] is None:
        assert intervals == []
    else:
        assert any(interval["slot"] == case["expected_slot"] and
                   case["start"] <= interval["start"] < interval["end"] <= case["end"]
                   for interval in intervals)


def test_spinning_ends_before_resolved_item_is_shown():
    changes = [(i * .125, 25., 25., .8, .8) for i in range(40)]
    coins = [(i * .5, 3) for i in range(10)]
    items = [(i * .25, None, "mushroom" if i >= 14 else None)
             for i in range(20)]
    intervals = classify_spinning(changes, coins, items)
    reserve = next(interval for interval in intervals if interval["slot"] == "reserve")
    assert reserve["end"] < 3.5


def test_review_item_labels_clear_on_hidden_frame_and_show_cached_roulette(monkeypatch):
    monkeypatch.setattr(MainWindow, "_refresh_sources", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    original_capture = window._capture
    window._capture = SimpleNamespace(position=0.)
    monkeypatch.setattr(window._coin_reader, "read", lambda frame: 5)
    try:
        frame = np.zeros((1080, 1920, 3), np.uint8)
        crop = cv2.imread(str(FIXTURES / "7k6Q_125.png"))
        frame[:crop.shape[0], :crop.shape[1]] = crop
        window._update_review_position(frame)
        assert window._review_item.text() == "Item: Mushroom · Pocket: Triple Mushroom"
        window._timeline = SimpleNamespace(item_spin_intervals=[
            dict(start=1., end=2., slot="reserve")])
        window._capture.position = 1.5
        window._update_review_position(frame)
        assert window._review_item.text() == "Item: Mushroom · Pocket: Spinning"
        window._timeline = None
        window._update_review_position(np.zeros_like(frame))
        assert window._review_item.text() == "Item: — · Pocket: —"
    finally:
        window._capture = original_capture
        window.close()


LOSS_TRACES = json.loads((FIXTURES / "loss_traces.json").read_text())


@pytest.mark.parametrize("case", LOSS_TRACES,
                         ids=lambda case: f"{case['source'][:4]}-{case['center']}")
def test_real_shocks_and_falls_do_not_become_item_uses(case):
    hits = classify_events(case["coin_samples"], case["black_times"])
    assert [event["kind"] for event in hits] == case["expected_hit_kinds"]
    assert classify_item_usages(case["item_samples"], hits,
                                coin_samples=case["coin_samples"]) == []
