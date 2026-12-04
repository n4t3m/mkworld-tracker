from __future__ import annotations

import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import ImageFont as _PILImageFont

# Create the stub font once, before any patching, using the real truetype path
# that load_default bundles internally (base64-encoded Aileron Regular).
# After the patch is active, truetype calls would recurse; this avoids that.
_STUB_FONT = _PILImageFont.load_default(size=20)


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


@pytest.fixture
def wait_for_review_frame():
    from PySide6.QtCore import QEventLoop, QTimer

    def wait(window, seconds):
        # Use the application's event loop rather than starving worker threads
        # with repeated QTest.qWait calls.
        loop = QEventLoop()
        timer = QTimer()
        def poll():
            window._update_frame()
            if window._review_seconds >= seconds - .11:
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
        assert window._review_seconds == pytest.approx(seconds, abs=.11)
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
