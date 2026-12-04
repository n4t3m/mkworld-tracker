"""Optional local model reader for Video Review result-board names."""
from __future__ import annotations

import base64
from collections import Counter
from difflib import SequenceMatcher
from functools import cached_property
import json
import logging
import os
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from mktracker.frame_geometry import screen_reader
from dotenv import dotenv_values

from mktracker.detection.font_decoder import FontDecoder
from mktracker.detection.local_text import predict_local_crops
from mktracker.detection.font_symbols import configured_font_path
from mktracker.detection.color_name_postprocess import (
    correct_colored_board, trim_yellow_green_pattern,
)
from mktracker.detection.team_results import _binary, _deslant
from mktracker.ocr_bundle import installed_bundle

logger = logging.getLogger(__name__)
_ROOT = Path.cwd()


def _setting(key: str) -> str:
    return os.environ.get(key) or dotenv_values(_ROOT / ".env").get(key) or ""


def _manual_checkpoint(color: bool) -> tuple[Path, Path] | None:
    prefix = "NAME_OCR_COLOR" if color else "NAME_OCR"
    config, checkpoint = (_setting(f"{prefix}_{suffix}") for suffix in ("CONFIG", "CHECKPOINT"))
    if config and checkpoint and Path(config).is_file() and Path(checkpoint).is_file():
        return Path(config), Path(checkpoint)
    return None


def needs_ocr_bundle() -> bool:
    return not installed_bundle() and not (_manual_checkpoint(False) and _manual_checkpoint(True))


def _checkpoint_paths(color: bool) -> tuple[Path, Path] | None:
    if manual := _manual_checkpoint(color):
        return manual
    if installed := installed_bundle():
        _, directory = installed
        variant = "color" if color else "dark"
        return directory / f"{variant}.yml", directory / f"{variant}.pdparams"
    return None


def ocr_runtime_configured() -> bool:
    python, source = (_setting(key) for key in ("NAME_OCR_PYTHON", "NAME_OCR_PADDLEOCR"))
    return bool(python and source and Path(python).is_file() and (Path(source) / "ppocr").is_dir())


def _font_binary(image: np.ndarray) -> np.ndarray:
    """Return dark glyphs on white for both bright and faded result text."""
    binary = _binary(image)
    border = np.concatenate((binary[:2, :].ravel(), binary[-2:, :].ravel(),
                             binary[:, :2].ravel(), binary[:, -2:].ravel()))
    return 255 - binary if np.mean(border < 127) > .6 else binary


def _correct_zero(image: np.ndarray, prediction: str, decoder: FontDecoder | None) -> str:
    if decoder is None or "o" not in prediction or not prediction.isascii():
        return prediction
    binary = _font_binary(image)
    reads = decoder.segment(binary)
    if len(reads) != len(prediction):
        return prediction
    corrected = list(prediction)
    for index, char in enumerate(prediction):
        if char != "o" or reads[index].char not in ("0", "０", "O", "Ｏ"):
            continue
        read = reads[index]
        mask = binary[read.top:read.top + read.height,
                      read.left:read.left + read.width] < 127
        scores = decoder._shape_scores(mask)
        def best(chars: str) -> float:
            return max(float(scores[i]) for i, glyph in enumerate(decoder.chars)
                       if glyph in chars)
        zero, lower, upper = best("0０"), best("oｏ"), best("OＯ")
        if zero >= .8 and zero - lower >= .035:
            corrected[index] = "0" if zero - upper >= .003 else "O"
    return "".join(corrected)


def _correct_short_one(image: np.ndarray, prediction: str,
                       decoder: FontDecoder | None) -> str:
    """Resolve a short digit/letter run only when the I glyph wins clearly."""
    if decoder is None or not re.fullmatch(r"[A-Z0-9]{3,4}", prediction):
        return prediction
    targets = [index for index in range(1, len(prediction))
               if prediction[index] == "1" and prediction[index - 1].isdigit()]
    if not targets:
        return prediction
    for left in range(0, min(25, image.shape[1] // 3), 2):
        binary = _font_binary(image[:, left:])
        reads = decoder.segment(binary)
        if len(reads) != len(prediction):
            continue
        corrected = list(prediction)
        for index in targets:
            read = reads[index]
            if read.width < 5 or read.height < 15:
                continue
            mask = binary[read.top:read.top + read.height,
                          read.left:read.left + read.width] < 127
            scores = decoder._shape_scores(mask, aspect_tolerance=.7,
                                           force_chars="1I")
            one = max(float(scores[i]) for i, char in enumerate(decoder.chars)
                      if char == "1")
            letter = max(float(scores[i]) for i, char in enumerate(decoder.chars)
                         if char == "I")
            if letter >= .65 and letter - one >= .12:
                corrected[index] = "I"
        return "".join(corrected)
    return prediction


def _recover_short_missing_i(image: np.ndarray, prediction: str,
                             decoder: FontDecoder | None) -> str:
    """Insert a visible capital I between two recognized digits."""
    if decoder is None or not re.fullmatch(r"[0-9]{2}", prediction):
        return prediction
    for left in range(0, min(25, image.shape[1] // 3), 2):
        binary = _font_binary(image[:, left:])
        reads = decoder.segment(binary)
        if len(reads) != 3:
            continue
        middle = reads[1]
        if min(read.height for read in reads) < 15 or middle.width < 5:
            continue
        mask = binary[middle.top:middle.top + middle.height,
                      middle.left:middle.left + middle.width] < 127
        scores = decoder._shape_scores(mask, aspect_tolerance=.7,
                                       force_chars="1I")
        one = max(float(scores[i]) for i, char in enumerate(decoder.chars)
                  if char == "1")
        letter = max(float(scores[i]) for i, char in enumerate(decoder.chars)
                     if char == "I")
        if letter >= .68 and letter - one >= .12:
            return prediction[0] + "I" + prediction[1]
        break
    return prediction


def _correct_dotted_initial_zero(image: np.ndarray, prediction: str,
                                 decoder: FontDecoder | None) -> str:
    """Read a near-tied round glyph as O in a dotted initialism."""
    if decoder is None or not re.fullmatch(r"(?:[A-Z]\.0\.|[A-Z]0\.|\.0\.|0\.)",
                                            prediction):
        return prediction
    for left in range(0, min(45, image.shape[1] // 3), 2):
        binary = _font_binary(image[:, left:])
        reads = decoder.segment(binary)
        if len(reads) != 4 or not re.fullmatch(r"[A-Z]", reads[0].char):
            continue
        if prediction[0].isalpha() and not decoder.equivalent(reads[0].char,
                                                               prediction[0]):
            continue
        read = reads[2]
        if (reads[0].score < .65 or reads[1].height > read.height * .35
                or reads[3].height > read.height * .35):
            continue
        mask = binary[read.top:read.top + read.height,
                      read.left:read.left + read.width] < 127
        scores = decoder._shape_scores(mask)
        zero = max(float(scores[i]) for i, char in enumerate(decoder.chars)
                   if char in "0０")
        letter = max(float(scores[i]) for i, char in enumerate(decoder.chars)
                     if char in "OＯ")
        if letter >= .82 and zero - letter <= .02:
            return reads[0].char + ".O."
        break
    return prediction


def _letter_components(binary: np.ndarray) -> list[tuple[int, int]]:
    """Return the horizontal extents of full-height glyphs."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((binary < 127).astype(np.uint8), 8)
    return sorted((int(x), int(x + width)) for x, _, width, height, area in stats[1:]
                  if 10 <= x <= binary.shape[1] * .8 and height >= 12 and area >= 25)


def _retry_dark_glyphs(image: np.ndarray, name: str, predict) -> str:
    """Check ambiguous narrow glyphs on independently cropped model inputs."""
    if re.fullmatch(r"[A-Z][0-9]1", name):
        candidate = name[:-1] + "I"
        canvas, widths = image, (.325, .4125)
    elif re.fullmatch(r"[A-Z]![A-Z]{2,4}", name):
        candidate = name.replace("!", "I")
        canvas, widths = _binary(image), (.675, .7375)
    else:
        return name
    crops = [canvas[3:-4, :round(image.shape[1] * fraction)] for fraction in widths]
    reads = predict(crops)
    if len(reads) == len(crops) and all(text == candidate and confidence >= .77
                                       for text, confidence in reads):
        return candidate
    return name


def _correct_tall_x(image: np.ndarray, name: str) -> str:
    """Distinguish printed X from x when both adjacent heights are visible."""
    match = re.search(r"[a-z]x[A-Z]", name)
    if match is None:
        return name
    binary = _binary(image)
    _, _, stats, _ = cv2.connectedComponentsWithStats((binary < 127).astype(np.uint8), 8)
    letters = sorted((int(x), int(y), int(height)) for x, y, _, height, area in stats[1:]
                     if 10 <= x <= image.shape[1] * .8 and height >= 12 and area >= 25)
    if len(letters) != len(name):
        return name
    index = match.start() + 1
    (_, lower_top, lower), (_, top, height), (_, upper_top, upper) = letters[index - 1:index + 2]
    if (height >= 1.22 * lower and lower_top - top >= 4
            and abs(top - upper_top) <= 2 and abs(height - upper) <= 2):
        return name[:index] + "X" + name[index + 1:]
    return name


def _read_separated_glyphs(image: np.ndarray, predict, decoder: FontDecoder | None) -> tuple[str, float]:
    """Verify two unusually far apart glyphs in an otherwise unread name cell."""
    if decoder is None:
        return "", 0.
    binary = _deslant(_binary(image))
    _, labels, stats, _ = cv2.connectedComponentsWithStats((binary < 127).astype(np.uint8), 8)
    letters = sorted((int(x), index, int(y), int(width), int(height))
                     for index, (x, y, width, height, area) in enumerate(stats[1:], 1)
                     if 10 <= x <= image.shape[1] * .65 and 14 <= height <= 35 and area >= 65)
    if len(letters) != 2:
        return "", 0.
    (left, left_label, top, width, height), (right, right_label, y, w, h) = letters
    if right - left - width < max(width, w):
        return "", 0.
    first = decoder.classify(labels[top:top+height, left:left+width] == left_label)
    second_mask = labels[y:y+h, right:right+w] == right_label
    second = decoder.classify(second_mask)
    if not first.verified or not first.char.isalnum() or not second.char.isalnum() or second.score < .90:
        return "", 0.
    glyph = cv2.copyMakeBorder(np.uint8(~second_mask) * 255, 3, 3, 3, 3,
                               cv2.BORDER_CONSTANT, value=255)
    reads = predict([glyph])
    if not reads or reads[0][1] < .80 or reads[0][0].casefold() != second.char.casefold():
        return "", 0.
    return f"{first.char} {second.char}", min(first.score, second.score, reads[0][1])


def _recover_short_tagged_tail(image: np.ndarray, prediction: str, predict=None) -> str:
    """Use strong row OCR to complete a model output ending inside a name.

    The board must already establish its two-letter tag before this is called.
    Keep the model's tag spelling and require the retry to agree with the
    visible suffix.
    """
    if len(prediction) < 2 or not prediction[:2].isalpha():
        return prediction
    tail = prediction[2:].lstrip(" ²Σ'’′")
    if len(tail) > 2:
        return prediction
    binary = _binary(image)
    components = _letter_components(binary)
    if len(components) < 5:
        return prediction
    # The suffix starts after the two tag letters and an optional raised
    # mark. Read it alone, excluding the pattern after the last letter.
    gaps = [(next_left - right, next_left) for (_, right), (next_left, _) in
            zip(components[1:3], components[2:4])]
    gap, left = max(gaps)
    if gap < 5:
        return prediction
    left = max(0, left - 7)
    right = max(end for _, end in components) + 12
    crops = [image[:, left:right], image[4:-6, left:right], image[4:-6, left:right + 13],
             binary[:, left:right], binary[4:-6, left:right]]
    reads = predict(crops) if predict is not None else predict_local_crops(crops, color=True)
    if len(reads) != len(crops):
        return prediction
    # Binarization improves text recovery but may shift letter case. When a
    # higher-confidence mask confirms the same letters, prefer the color crop.
    masked = {}
    for text, confidence in reads[3:]:
        key = text.strip().casefold()
        masked[key] = max(confidence, masked.get(key, 0.))
    raw = [(text, max(confidence, masked.get(text.strip().casefold(), 0.)))
           for text, confidence in reads[:3] if confidence >= .65]
    reads = raw + reads[3:]
    expected = tail.casefold()
    for text, confidence in sorted(reads, key=lambda read: -read[1]):
        candidate = text.strip()
        if confidence >= (.75 if tail else .8) and len(candidate) >= 4 and candidate.isalpha():
            characters = iter(candidate.casefold())
            if all(character in characters for character in expected):
                return prediction[:2] + " " + candidate
    return prediction


def _restore_visible_word_gap(image: np.ndarray, prediction: str, predict=None) -> str:
    """Insert a space when both pixels and row OCR show a word boundary.

    This keeps the model's letter choices. The row OCR only proposes where to
    split, after a large gap among real letter components in the image.
    """
    if not prediction.isascii() or not prediction.isalpha() or len(prediction) < 5:
        return prediction
    binary = _binary(image)
    components = _letter_components(binary)
    if len(components) < 4:
        return prediction
    gaps = [(x2 - right, right, x2)
            for (_, right), (x2, _) in zip(components, components[1:])]
    gap, left, right = max(gaps)
    if gap < 7:
        return prediction
    split = (left + right) // 2
    end = max(right for _, right in components) + 12
    crops = [image[3:-4, :end], binary[3:-4, :end],
             image[3:-4, :split], image[3:-4, split:end]]
    reads = predict(crops) if predict is not None else predict_local_crops(crops)
    for text, confidence in reads[:2]:
        words = text.strip().split()
        if (confidence >= .7 and len(words) == 2
                and "".join(words).casefold() == prediction.casefold()):
            return prediction[:len(words[0])] + " " + prediction[len(words[0]):]
    reads = reads[2:]
    if len(reads) != 2 or min(confidence for _, confidence in reads) < .7:
        return prediction
    first, second = (text.strip() for text, _ in reads)
    if (not first.isalpha() or not second.isalpha() or
            prediction[:len(first)].casefold() != first.casefold() or
            len(prediction) - len(first) != len(second) or
            SequenceMatcher(None, prediction[len(first):].casefold(),
                            second.casefold()).ratio() < .6):
        return prediction
    return prediction[:len(first)] + " " + prediction[len(first):]


def _compact_board_predictions(crops, predictions, predict):
    """Retry short team names with less room for the bar's background."""
    keys = ["".join(char.casefold() for char in name if char.isalpha())
            for name, _ in predictions]
    prefixes = Counter(key[:2] for key in keys if len(key) >= 4)
    candidates = [index for index, (key, (_, confidence)) in enumerate(zip(keys, predictions))
                  if 2 <= len(key) <= 5 and prefixes[key[:2]] >= 2
                  and confidence < .88 and crops[index].shape[1] >= 300]
    endings = [index for index, (key, (name, confidence)) in enumerate(zip(keys, predictions))
               if 6 <= len(key) <= 12 and prefixes[key[:2]] >= 2
               and confidence < .96 and crops[index].shape[1] >= 300
               and name.strip()[-1:].isalpha()]
    if not candidates and not endings:
        return predictions

    def narrower(index, fraction):
        crop = trim_yellow_green_pattern(crops[index])
        return crop[:, :round(crop.shape[1] * fraction)]

    compact = [narrower(index, .55) for index in candidates]
    compact.extend(narrower(index, fraction) for index in endings for fraction in (.8, .65))
    rereads = predict(compact, width=320)
    if len(rereads) != len(compact):
        return predictions
    retried = predictions.copy()
    for index, (name, confidence) in zip(candidates, rereads):
        key = "".join(char.casefold() for char in name if char.isalpha())
        previous = keys[index]
        if (len(key) >= max(3, len(previous)) and key[:2] == previous[:2]
                and confidence >= .8 and confidence - predictions[index][1] >= .12):
            retried[index] = name, confidence
    for offset, index in enumerate(endings):
        start = len(candidates) + 2 * offset
        variants = rereads[start:start + 2]
        # Both widths must agree and preserve the original lettering. An
        # insertion inside the name also needs a clear confidence gain.
        added = ["".join(char.casefold() for char in name if char.isalpha())
                 for name, _ in variants]
        previous = keys[index]
        if added[0] == added[1] and len(added[0]) == len(previous) + 1:
            longer = added[0]
            confidence = min(score for _, score in variants)
            extends_name = longer.startswith(previous) and confidence >= .88
            original = "".join(predictions[index][0].casefold().split())
            compact_names = ["".join(name.casefold().split()) for name, _ in variants]
            fills_gap = (confidence >= max(.86, predictions[index][1] + .05)
                         and all(any(compact[i].isalpha() and compact[:i] + compact[i + 1:] == original
                                     for i in range(2, len(compact) - 1))
                                 for compact in compact_names))
            if extends_name or fills_gap:
                retried[index] = max(variants, key=lambda item: item[1])
                continue
        for (name, confidence), key in zip(variants, added):
            if key == previous and name.endswith("♪") and confidence >= .82:
                retried[index] = name, confidence
                break
    return retried


class NameModelReader:
    """Keep one external Paddle worker loaded across result frames."""

    supports_narrow_ranks = True

    def __init__(self, *, color: bool = False) -> None:
        self.process: subprocess.Popen | None = None
        self.disabled = False
        self.color = color
        self._font_path = configured_font_path()

    @cached_property
    def decoder(self) -> FontDecoder | None:
        """Load optional glyph templates only when checking a name."""
        font = self._font_path
        if font and Path(font).is_file():
            try:
                return FontDecoder(font)
            except (OSError, ValueError):
                logger.warning("Could not load game font for name model correction")
        return None

    @staticmethod
    def available() -> bool:
        return ocr_runtime_configured() and _checkpoint_paths(False) is not None

    @staticmethod
    def color_available() -> bool:
        return NameModelReader.available() and _checkpoint_paths(True) is not None

    def _start(self) -> bool:
        if self.disabled:
            return False
        if self.process is not None:
            return True
        if not (self.color_available() if self.color else self.available()):
            return False
        paths = _checkpoint_paths(self.color)
        if paths is None:
            return False
        config, checkpoint = paths
        try:
            self.process = subprocess.Popen(
                [_setting("NAME_OCR_PYTHON"), "-X", "utf8", str(Path(__file__).with_name("name_ocr_worker.py")),
                 "--config", str(config),
                 "--checkpoint", str(checkpoint),
                 "--paddleocr", _setting("NAME_OCR_PADDLEOCR")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, cwd=_ROOT,
            )
            ready = self._reply()
            logger.info("Name OCR worker ready (%s)", ready.get("backend", "dynamic"))
            return True
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Name OCR model unavailable: %s", error)
            self.close()
            self.disabled = True
            return False

    def _reply(self) -> dict:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            if line.startswith("MKW_OCR:"):
                response = json.loads(line[len("MKW_OCR:"):])
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response
        raise RuntimeError("Name OCR worker exited")

    def predict_crops(self, crops: list[np.ndarray], *, width: int = 320) -> list[tuple[str, float]]:
        """Recognize a batch of raw name cells with the selected checkpoint."""
        if not crops or not self._start():
            return []
        try:
            payload = {"width": width,
                       "crops": [base64.b64encode(cv2.imencode(".png", crop)[1]).decode("ascii")
                                 for crop in crops]}
            assert self.process is not None and self.process.stdin is not None
            self.process.stdin.write(json.dumps(payload) + "\n")
            self.process.stdin.flush()
            predictions = self._reply()["results"]
            if len(predictions) != len(crops):
                raise RuntimeError("Name OCR worker returned the wrong number of rows")
            return [(str(name), float(confidence)) for name, confidence in predictions]
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            logger.warning("Name OCR model read failed: %s", error)
            self.close()
            self.disabled = True
            return []

    @screen_reader
    def read(self, frame: np.ndarray, result: dict) -> dict:
        """Read names in the located rows while retaining their rank evidence."""
        if result.get("type") != "race" or not result.get("row_centers") or not self._start():
            return result
        h, w = frame.shape[:2]
        rows = []
        for rank, center in sorted(result["row_centers"].items()):
            if not 1 <= rank <= 24 or not 0 <= center < h:
                continue
            y1, y2 = max(0, round(center - h * 24 / 1080)), min(h, round(center + h * 36 / 1080))
            crop_x = result.get("name_crop_x")
            if crop_x is None:
                x1, x2 = round(w * 1267 / 1920), round(w * 1667 / 1920)
            else:
                x1, x2 = round(w * crop_x[0]), round(w * crop_x[1])
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                rows.append((rank, crop))
        if not rows:
            return result
        colored = result.get("name_crop_x") is not None
        cached = result.get("_model_name_predictions")
        predictions = ([cached[rank] for rank, _ in rows]
                       if cached is not None and all(rank in cached for rank, _ in rows)
                       else self.predict_crops([
                           trim_yellow_green_pattern(crop) if colored else crop
                           for _, crop in rows
                       ], width=320))
        if len(predictions) != len(rows):
            return result
        if colored:
            predictions = _compact_board_predictions(
                [crop for _, crop in rows],
                predictions, self.predict_crops,
            )
        updated = dict(result)
        updated.pop("_model_name_predictions", None)
        names = dict(result["results"])
        confidences = dict(result.get("confidences", {}))
        adjusted = (correct_colored_board(
            [(crop, name.strip()) for (_, crop), (name, _) in zip(rows, predictions)], self.decoder)
            if colored else [name.strip() for name, _ in predictions])
        if colored:
            tagged = {name[:2].casefold() for name in adjusted
                      if len(name) >= 3 and name[:2].isalpha() and name[2] in "²Σ"}
            recovered = [(_recover_short_tagged_tail(crop, name, self.predict_crops)
                          if name[:2].casefold() in tagged else name)
                         for (_, crop), name in zip(rows, adjusted)]
            if recovered != adjusted:
                adjusted = correct_colored_board(
                    [(crop, name) for (_, crop), name in zip(rows, recovered)], self.decoder)
        adjusted = [_restore_visible_word_gap(crop, name, self.predict_crops)
                    for (_, crop), name in zip(rows, adjusted)]
        glyph_reviews = dict(result.get("glyph_reviews", {}))
        for (rank, crop), (raw_name, confidence), name in zip(rows, predictions, adjusted):
            if colored and (confidence < .30 or len(name) < 2 and confidence < .8):
                recovered, recovered_confidence = _read_separated_glyphs(crop, self.predict_crops, self.decoder)
                if recovered:
                    name, confidence = recovered, recovered_confidence
            name = _correct_zero(crop, name.strip(), self.decoder)
            font_checked = name
            name = _correct_short_one(crop, name, self.decoder)
            name = _recover_short_missing_i(crop, name, self.decoder)
            name = _correct_dotted_initial_zero(crop, name, self.decoder)
            if not colored:
                name = _retry_dark_glyphs(crop, name, self.predict_crops)
                name = _correct_tall_x(crop, name)
            if (len(name) >= 2 and confidence >= .3) or (len(name) == 1 and confidence >= .8):
                names[rank] = name
                confidences[rank] = confidence * 100
                if name != font_checked:
                    glyph_reviews[rank] = {"needs_review": True}
                if colored and any(symbol in name and symbol not in raw_name
                                   for symbol in ("²", "Σ")):
                    # A restored symbol needs corroboration. Raised 2 and
                    # prime in particular can look alike at video resolution.
                    glyph_reviews[rank] = {"needs_review": True}
        updated["results"] = sorted(names.items())
        updated["confidences"] = confidences
        updated["glyph_reviews"] = glyph_reviews
        return updated

    def close(self) -> None:
        if self.process is not None:
            if self.process.poll() is None and self.process.stdin is not None:
                try:
                    self.process.stdin.write('{"shutdown": true}\n')
                    self.process.stdin.flush()
                    self._reply()
                except (OSError, RuntimeError, ValueError):
                    pass
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            self.process = None
