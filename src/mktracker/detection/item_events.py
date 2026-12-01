"""Recorded item HUD intervals and legacy use-cue helpers."""
from __future__ import annotations


def classify_item_held(samples: list[tuple], spinning: list[dict] = ()) -> list[dict]:
    """Keep intervals with repeated item readings in either HUD slot."""
    intervals = []
    for slot, offset in (("main", 1), ("reserve", 2)):
        current = None
        start = end = 0.0
        count = 0

        def finish() -> None:
            if current is not None and count >= 2 and end - start >= .2:
                intervals.append(dict(start=round(start, 3), end=round(end, 3),
                                      slot=slot, item=current))

        for sample in samples:
            seconds = sample[0]
            item = sample[offset] if len(sample) > offset else None
            if any(interval["slot"] == slot and interval["start"] <= seconds <= interval["end"]
                   for interval in spinning):
                item = None
            if item in (None, "empty", "spinning"):
                continue
            if item == current and seconds - end <= .75:
                end = seconds
                count += 1
            else:
                finish()
                current = item
                start = end = seconds
                count = 1
        finish()
    return sorted(intervals, key=lambda interval: (interval["start"], interval["slot"]))


_STACKS = {
    "banana": ("banana", 1), "triple_banana": ("banana", 3),
    "mushroom": ("mushroom", 1), "double_mushroom": ("mushroom", 2),
    "triple_mushroom": ("mushroom", 3),
    "green_shell": ("green_shell", 1), "triple_green_shell": ("green_shell", 3),
    "red_shell": ("red_shell", 1), "triple_red_shell": ("red_shell", 3),
}


def classify_spinning(changes: list[tuple[float, float, float]],
                      coin_samples: list[tuple[float, int | None]],
                      item_samples: list[tuple] = ()) -> list[dict]:
    """Find sustained, rapid icon cycling while the race HUD is visible."""
    intervals = []
    for slot, offset in (("main", 1), ("reserve", 2)):
        active = None
        for index in range(5, len(changes)):
            recent = changes[index - 5:index + 1]
            hits = (sum(sample[offset] > 18 for sample in recent)
                    if recent[-1][0] - recent[0][0] <= 1.0 else 0)
            if hits >= 5:
                if active is None:
                    active = [recent[0][0], recent[-1][0]]
                else:
                    active[1] = recent[-1][0]
            elif hits < 2 and active is not None:
                intervals.append((slot, *active))
                active = None
        if active is not None:
            intervals.append((slot, *active))
    result = []
    for slot, start, end in intervals:
        if end - start < 1.0:
            continue
        visible = sum(start <= seconds <= end and count is not None
                      for seconds, count in coin_samples)
        slot_index = 3 if slot == "main" else 4
        edge_samples = [sample[slot_index] for sample in changes
                        if len(sample) > slot_index and start <= sample[0] <= end]
        slot_visible = (not edge_samples or
                        sum(value >= .3 for value in edge_samples) >= len(edge_samples) * .5)
        if visible >= 2 and slot_visible:
            item_index = 1 if slot == "main" else 2
            readings = [(sample[0], sample[item_index]) for sample in item_samples
                        if len(sample) > item_index and start <= sample[0] <= end + 1]
            for first, second, third in zip(readings, readings[1:], readings[2:]):
                if (first[1] not in (None, "empty", "spinning")
                        and first[1] == second[1] == third[1]
                        and .4 <= third[0] - first[0] <= .7):
                    # The settled icon may appear between 4 Hz samples.
                    end = min(end, first[0] - .13)
                    break
            if end > start:
                result.append(dict(start=round(start, 3), end=round(end, 3), slot=slot))
    return sorted(result, key=lambda interval: interval["start"])


def classify_item_usages(samples: list[tuple], hit_events: list[dict],
                         spinning: list[dict] = (),
                         coin_samples: list[tuple[float, int | None]] = ()) -> list[dict]:
    """Report stack decreases and sustained departures from a visible slot.

    A missing/ambiguous frame breaks continuity. An empty slot must remain
    visible for at least 0.75 seconds; a brief roulette transition is ignored.
    Coin-loss hits and falls suppress nearby item-loss cues.
    """
    runs: list[tuple] = []
    for sample in samples:
        seconds, value = sample[:2]
        reserve = sample[2] if len(sample) > 2 else None
        if value is None:
            continue
        if runs and value == runs[-1][0] and seconds - runs[-1][2] <= .4:
            name, start, _, count, reserves = runs[-1]
            runs[-1] = (name, start, seconds, count + 1,
                        reserves + ([(seconds, reserve)] if reserve is not None else []))
        else:
            runs.append((value, seconds, seconds, 1,
                         [(seconds, reserve)] if reserve is not None else []))
    events = []
    for old, new in zip(runs, runs[1:]):
        old_name, _, old_end, old_count, old_reserves = old
        new_name, new_start, new_end, new_count, _ = new
        if old_count < 2 or new_count < 2 or new_start - old_end > .75:
            continue
        if any(abs(event["seconds"] - new_start) <= 1.5 for event in hit_events):
            continue
        if any(interval["start"] - .5 <= new_start <= interval["end"] + .5
               for interval in spinning):
            continue
        old_stack = _STACKS.get(old_name)
        new_stack = _STACKS.get(new_name)
        if old_stack and new_stack and old_stack[0] == new_stack[0] and old_stack[1] > new_stack[1]:
            events.append(dict(seconds=new_start, item=old_stack[0], uses=old_stack[1] - new_stack[1],
                               cue="stack_decrease"))
        elif (old_name not in ("empty", "spinning") and new_name not in ("empty", "spinning")
              and old_name != new_name and len(old_reserves) >= 2
              and old_reserves[-1][1] == old_reserves[-2][1] == new_name
              and old_end - old_reserves[-1][0] <= .4):
            events.append(dict(seconds=new_start, item=old_name, uses=1,
                               cue="reserve_promoted"))
        elif (old_name not in ("empty", "spinning") and new_name == "empty"
              and new_end - new_start >= .75
              and (not coin_samples or sum(new_start <= t <= new_end and n is not None
                                           for t, n in coin_samples) >= 2)):
            # The HUD shows the item leaving the slot; this is a use cue, not
            # proof that the player activated it. Keep that distinction in UI.
            events.append(dict(seconds=new_start, item=old_name, uses=1,
                               cue="left_slot"))
    return events
