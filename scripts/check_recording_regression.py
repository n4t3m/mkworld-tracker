"""Replay a local recording through Live View and Video Review against labeled results."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import unicodedata


def name_parts(name: str) -> tuple[str, list[tuple[int, str]], list[tuple[int, str]]]:
    """Keep spelling, whitespace, and punctuation or symbols separately."""
    text = []
    spacing = []
    symbols = []
    for character in unicodedata.normalize("NFC", name):
        if character.isspace():
            spacing.append((len(text), character))
        elif unicodedata.category(character)[0] in "PS":
            symbols.append((len(text), character))
        else:
            text.append(character)
    return "".join(text), spacing, symbols


def folded_spelling(text: str) -> tuple[str, ...]:
    # Keep character boundaries so a spelling such as "Straße" never matches "Strasse".
    return tuple(character.casefold() for character in text)


def load_expectations(path: Path) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.keys() - {"races", "live_final_standings"}:
        raise ValueError("Expected an object containing races and optional live_final_standings")
    races = spec.get("races")
    if not isinstance(races, list) or not races:
        raise ValueError("Provide at least one expected race")
    if not isinstance(spec.get("live_final_standings", False), bool):
        raise ValueError("live_final_standings must be true or false")
    for number, race in enumerate(races, 1):
        if (not isinstance(race, dict) or
                race.keys() - {"course", "min_placements", "placements", "finish_seconds", "results_seconds"}
                or not isinstance(race.get("course"), str) or not race["course"].strip()):
            raise ValueError(f"Race {number} needs a course and valid expectation fields")
        minimum = race.get("min_placements", 0)
        if type(minimum) is not int or not 0 <= minimum <= 24:
            raise ValueError(f"Race {number} min_placements must be an integer from 0 to 24")
        placements = race.get("placements", {})
        if not isinstance(placements, dict) or any(
            rank not in {str(place) for place in range(1, 25)} or not isinstance(name, str) or not name.strip()
            for rank, name in placements.items()
        ):
            raise ValueError(f"Race {number} placements must map ranks 1–24 to names")
        for key in ("finish_seconds", "results_seconds"):
            if key in race:
                limits = race[key]
                if (not isinstance(limits, list) or len(limits) != 2 or
                        any(type(limit) not in (int, float) for limit in limits) or
                        not 0 <= limits[0] <= limits[1] < float("inf")):
                    raise ValueError(f"Race {number} {key} must be a [first, last] range in seconds")
    return spec


def check_races(
    label: str, expected: list[dict], observed: list[dict], *, review: bool,
) -> tuple[list[str], list[dict]]:
    errors = []
    name_warnings = []
    if len(observed) != len(expected):
        errors.append(f"{label} found {len(observed)} races, expected {len(expected)}")
    for number, (wanted, actual) in enumerate(zip(expected, observed), 1):
        prefix = f"{label} race {number}"
        course = actual["course"] if review else actual["track_name"]
        if course != wanted["course"]:
            errors.append(f"{prefix} course was {course!r}, expected {wanted['course']!r}")
        rows = (actual["placements"] if review else
                [(row["place"], row["name"]) for row in actual["placements"]])
        names = {str(rank): name for rank, name in rows if name and name.strip()}
        minimum = wanted.get("min_placements", 0)
        if len(names) < minimum:
            errors.append(f"{prefix} has {len(names)} placements, expected at least {minimum}")
        wanted_names = wanted.get("placements", {})
        spellings = Counter(folded_spelling(name_parts(name)[0]) for name in wanted_names.values())
        for rank, name in wanted_names.items():
            observed_name = names.get(rank)
            if observed_name is None:
                errors.append(f"{prefix} rank {rank} is missing, expected {name!r}")
                continue
            normalized_name = unicodedata.normalize("NFC", name)
            normalized_observed = unicodedata.normalize("NFC", observed_name)
            if normalized_observed == normalized_name:
                continue
            text, spacing, symbols = name_parts(name)
            read_text, read_spacing, read_symbols = name_parts(observed_name)
            spelling = folded_spelling(text)
            if not spelling or spelling != folded_spelling(read_text):
                errors.append(f"{prefix} rank {rank} OCR read {observed_name!r}, expected {name!r}")
                continue
            if spellings[spelling] > 1:
                errors.append(f"{prefix} rank {rank} read {observed_name!r}, expected {name!r}; "
                              "labeled players share this normalized spelling")
                continue
            differences = []
            if text != read_text:
                differences.append("capitalization")
            if spacing != read_spacing:
                differences.append("spacing")
            if symbols != read_symbols:
                differences.append("symbols")
            if (spacing == read_spacing and symbols == read_symbols
                    and normalized_name.casefold() != normalized_observed.casefold()):
                # Spacing and symbols can swap order in the same gap.
                differences.extend(("spacing", "symbols"))
            if differences:
                name_warnings.append({
                    "workflow": label, "race": number, "rank": int(rank),
                    "expected": name, "observed": observed_name, "differences": differences,
                })
        if review:
            for field in ("finish", "results"):
                if limits := wanted.get(f"{field}_seconds"):
                    seconds = actual[field]
                    if seconds is None or not limits[0] <= seconds <= limits[1]:
                        errors.append(f"{prefix} {field} was {seconds}, expected {limits[0]}–{limits[1]}s")
    return errors, name_warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("expectations", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for logs and caches")
    parser.add_argument("--check-ui", action="store_true", help="Also exercise playback and seeks offscreen")
    parser.add_argument("--timeout-seconds", type=int, default=3600, help="Wall-clock limit per workflow")
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_file() or args.timeout_seconds <= 0:
        parser.error("Supply a local video file and a positive timeout")
    try:
        spec = load_expectations(args.expectations)
        output.mkdir(parents=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    scripts = Path(__file__).resolve().parent
    expected = spec["races"]
    errors = []
    name_warnings = []
    for label, script, folder, extra in (
        ("Live View", "simulate_live_view.py", "live", []),
        ("Video Review", "verify_video_timeline.py", "review",
         ["--fresh", *(["--check-ui"] if args.check_ui else [])]),
    ):
        destination = output / folder
        command = [sys.executable, str(scripts / script), str(source), "--output", str(destination),
                   "--expected-races", str(len(expected)), *extra]
        print(f"Running {label} on {source.name}", flush=True)
        try:
            subprocess.run(command, check=True, timeout=args.timeout_seconds)
            if folder == "live":
                summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
                if summary["worker_errors"] or summary["pending_workers"]:
                    errors.append("Live View left failed or unfinished workers")
                records = summary["match_records"]
                if len(records) != 1:
                    errors.append(f"Live View saved {len(records)} matches, expected one")
                    continue
                record = json.loads(Path(records[0]).read_text(encoding="utf-8"))
                if spec.get("live_final_standings") and not record.get("final_standings"):
                    errors.append("Live View did not save final standings")
                observed = record["races"]
            else:
                observed = json.loads((destination / "verification.json").read_text(encoding="utf-8"))
            race_errors, race_warnings = check_races(label, expected, observed, review=folder == "review")
            errors.extend(race_errors)
            name_warnings.extend(race_warnings)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            errors.append(f"{label} replay failed ({error})")
    report = {"passed": not errors, "errors": errors, "name_warnings": name_warnings}
    (output / "regression.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for warning in name_warnings:
        differences = ", ".join(warning["differences"])
        print(f"{warning['workflow']} race {warning['race']} rank {warning['rank']} "
              f"warning ({differences}): read {warning['observed']!r}, expected {warning['expected']!r}")
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"Both workflows matched the {len(expected)} labeled races.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
