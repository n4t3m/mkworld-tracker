from __future__ import annotations

import os
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import ImageFont as _PILImageFont

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Create the stub font once, before any patching, using the real truetype path
# that load_default bundles internally (base64-encoded Aileron Regular).
# After the patch is active, truetype calls would recurse; this avoids that.
_STUB_FONT = _PILImageFont.load_default(size=20)


def pytest_addoption(parser):
    parser.addoption(
        "--run-ocr-inference", action="store_true",
        help="enable OCR integration tests that need local models or the game font",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-ocr-inference"):
        return
    skip = pytest.mark.skip(reason="requires --run-ocr-inference")
    for item in items:
        if item.get_closest_marker("ocr_inference") or item.get_closest_marker("ocr_font"):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def empty_ocr_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("ocr-disabled")


@pytest.fixture(autouse=True)
def isolate_ocr_runtime(request, monkeypatch, empty_ocr_cache):
    from mktracker import ocr_bundle
    from mktracker.detection import font_symbols, name_model

    if request.node.get_closest_marker("ocr_inference"):
        if not name_model.NameModelReader.color_available():
            pytest.skip("Configure both OCR checkpoints and the PaddleOCR runtime")
    else:
        monkeypatch.setattr(name_model, "_setting", lambda _key: "")
        monkeypatch.setattr(ocr_bundle, "data_dir", lambda: empty_ocr_cache)

        def unexpected_worker(_reader):
            pytest.fail("Unexpected PaddleOCR worker in a deterministic test")

        monkeypatch.setattr(name_model.NameModelReader, "_start", unexpected_worker)
    if not (request.node.get_closest_marker("ocr_font") or
            request.node.get_closest_marker("ocr_inference")):
        monkeypatch.delenv(font_symbols.FONT_KEY, raising=False)
        monkeypatch.setattr(font_symbols, "_configured_path", lambda *_args: "")


@pytest.fixture
def screenshot_ocr():
    """Replay recognition only after checking the requested pixels and batch width."""
    from collections import deque

    import cv2
    import numpy as np

    class ScreenshotOCR:
        disabled = False
        supports_narrow_ranks = True

        def __init__(self, frame, *batches, tolerance=2, source_left=0):
            self.frame = frame
            self.batches = deque(batches)
            self.tolerance = tolerance
            self.source_left = source_left

        def predict_crops(self, crops, *, width=320):
            assert self.batches, "Unexpected OCR batch"
            expected_width, cells = self.batches.popleft()
            assert width == expected_width
            assert len(crops) == len(cells)
            for crop, (box, label) in zip(crops, cells):
                left, top, right, bottom = box
                left += self.source_left
                right += self.source_left
                expected = self.frame[top:bottom, left:right]
                if np.array_equal(crop, expected):
                    continue
                # Allow small contour/rounding differences. Locate the same
                # center pixels and require all four edges to stay nearby.
                margin = self.tolerance
                h, w = expected.shape[:2]
                assert min(h, w) > 4 * margin and margin, (box, label)
                template = expected[2*margin:h-2*margin, 2*margin:w-2*margin]
                assert crop.shape[0] >= template.shape[0] and crop.shape[1] >= template.shape[1], (box, label)
                difference = cv2.matchTemplate(crop, template, cv2.TM_SQDIFF)
                _, _, (x, y), _ = cv2.minMaxLoc(difference)
                assert np.array_equal(crop[y:y+template.shape[0], x:x+template.shape[1]], template), (box, label)
                actual = (left + 2*margin - x, top + 2*margin - y)
                edges = (*actual, actual[0] + crop.shape[1], actual[1] + crop.shape[0])
                reference = left, top, right, bottom
                assert all(abs(a - b) <= margin for a, b in zip(edges, reference)), (edges, reference, label)
            return [(label, .99) if label else ("", 0.) for _, label in cells]

        def assert_finished(self):
            assert not self.batches, "The reader was never asked for expected screen crops"

    return ScreenshotOCR


@pytest.fixture
def rank_ocr():
    """Supply annotated rank digits to tests focused on grid metadata."""
    class RankOCR:
        supports_narrow_ranks = True

        def __init__(self, ranks):
            self.ranks = tuple(ranks)

        def predict_crops(self, crops, *, width):
            assert width == 64
            assert len(crops) == len(self.ranks)
            return [(str(rank), .99) if rank else ("", 0.) for rank in self.ranks]

    return RankOCR


@pytest.fixture(scope="session", autouse=True)
def isolate_discord_webhooks(tmp_path_factory):
    from mktracker import discord_webhook

    transport = discord_webhook.urllib

    def blocked_post(*_args, **_kwargs):
        raise transport.error.URLError("Discord transport is disabled during tests")

    # Keep isolation through interpreter shutdown, including late callbacks.
    discord_webhook._ENV_PATH = tmp_path_factory.mktemp("discord") / ".env"
    discord_webhook.urllib = SimpleNamespace(
        error=transport.error,
        request=SimpleNamespace(Request=transport.request.Request, urlopen=blocked_post),
    )


@pytest.fixture(scope="session", autouse=True)
def isolate_desktop_environment(tmp_path_factory):
    from PySide6.QtCore import QSettings
    from mktracker import debug_config, gemini_client
    from mktracker.capture import video_source

    root = tmp_path_factory.mktemp("settings")
    # The app uses QSettings' default format, which would otherwise read the
    # developer's registry or account settings during window tests.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gemini_client, "_ENV_PATH", root / "gemini.env")
        patch.setattr(debug_config, "_ENV_PATH", root / "debug.env")
        patch.setattr(video_source, "enumerate_cameras", lambda *_args: ())

        def unexpected_camera(_capture, _index):
            raise AssertionError("Mock camera access in tests")

        patch.setattr(video_source.VideoCapture, "open", unexpected_camera)
        original = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
            QSettings.setPath(QSettings.Format.IniFormat, scope, str(root / scope.name))
        try:
            yield
        finally:
            QSettings.setDefaultFormat(original)


@pytest.fixture(scope="session", autouse=True)
def block_external_http():
    from urllib.error import URLError
    from urllib.parse import urlsplit
    from urllib.request import OpenerDirector, Request

    attempts = []
    open_request = OpenerDirector.open

    def open_locally(opener, request, *args, **kwargs):
        url = request.full_url if isinstance(request, Request) else request
        target = urlsplit(url)
        if target.scheme in ("http", "https") and target.hostname not in ("localhost", "127.0.0.1", "::1"):
            # Omit paths, query strings and headers, which may contain keys.
            attempts.append(target.hostname or "<missing hostname>")
            raise URLError("External HTTP is disabled during tests")
        return open_request(opener, request, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(OpenerDirector, "open", open_locally)
        yield
        assert not attempts, f"Unmocked external HTTP requests to {sorted(set(attempts))}"


@pytest.fixture
def review_clock(monkeypatch):
    now = [100.0]
    # Patch MainWindow's reference without changing the standard library clock.
    monkeypatch.setattr("mktracker.ui.main_window.time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


@pytest.fixture
def wait_for_review_frame(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from PySide6.QtCore import QEventLoop, QTimer
    from mktracker.review_playback import ReviewPlaybackRunner

    # The UI still uses real background HUD reads. Spawn is tested separately
    # so interpreter startup does not consume the UI's frame deadline.
    monkeypatch.setattr("mktracker.ui.main_window.ReviewPlaybackRunner",
                        lambda: ReviewPlaybackRunner(executor=ThreadPoolExecutor(max_workers=1)))

    def wait(window, seconds):
        # Use the application's event loop rather than starving worker threads
        # with repeated QTest.qWait calls.
        loop = QEventLoop()
        timer = QTimer()
        def poll():
            window._update_frame()
            if window._paused or window._review_seconds >= seconds - .11:
                loop.quit()
        timer.timeout.connect(poll)
        timer.start(10)
        timeout = QTimer()
        timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        timeout.start(5000)
        loop.exec()
        timer.stop()
        timeout.stop()
        assert window._review_seconds == pytest.approx(seconds, abs=.11), window.statusBar().currentMessage()
    return wait


@pytest.fixture(scope="session")
def stub_fonts():
    """Patch font loading so generate_table tests run without real font files.

    _ensure_font normally downloads TTF files from Google Fonts on first run.
    ImageFont.truetype normally opens those files.  Both are replaced here:
    - _ensure_font returns a dummy Path (never opened as a file)
    - ImageFont.truetype returns a pre-built Pillow built-in font

    Tests checking PNG dimensions/format/mode are unaffected by render fidelity.
    """

    def _stub_truetype(path, size=12, **kwargs):
        return _STUB_FONT

    with (
        unittest.mock.patch(
            "mktracker.table_generator._ensure_font", lambda name: Path(name)
        ),
        unittest.mock.patch("PIL.ImageFont.truetype", _stub_truetype),
    ):
        yield
