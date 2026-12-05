import hashlib
from io import BytesIO
import json
from urllib.error import URLError
from zipfile import ZipFile

import pytest

from mktracker import ocr_bundle


def _archive(extra=None):
    output = BytesIO()
    with ZipFile(output, "w") as bundle:
        for file in ocr_bundle.FILES:
            bundle.writestr(file, file)
        if extra:
            bundle.writestr(extra, b"unexpected")
    return output.getvalue()


def _asset(content, *, digest=True):
    asset = {"name": ocr_bundle.ASSET, "size": len(content), "state": "uploaded"}
    if digest:
        asset["digest"] = "sha256:" + hashlib.sha256(content).hexdigest()
    return asset


def _github(monkeypatch, releases, content, checksum=b""):
    requests = []

    def get(request, timeout):
        assert request.get_method() == "GET"
        url = request.full_url
        requests.append(url)
        if url.startswith("https://api.github.com/"):
            return BytesIO(json.dumps(releases).encode())
        if url.endswith(".sha256"):
            return BytesIO(checksum)
        return BytesIO(content)

    monkeypatch.setattr(ocr_bundle, "urlopen", get)
    return requests


def test_installs_latest_compatible_and_downloads_again_if_missing(tmp_path, monkeypatch):
    content = _archive()
    releases = [
        {"tag_name": "ocr-v2.10.0"},
        {"tag_name": "ocr-v1.40.0", "prerelease": True},
        {"tag_name": "ocr-v1.39.0", "draft": True},
        {"tag_name": "ocr-v1.30.0", "assets": []},
        {"tag_name": "ocr-v1.9.0"},
        {"tag_name": "ocr-v1.10.0"},
    ]
    for release in releases:
        release.setdefault("assets", [_asset(content)])
    requests = _github(monkeypatch, releases, content)

    tag, folder = ocr_bundle.install_bundle(tmp_path)
    assert tag == "ocr-v1.10.0"
    assert requests[-1].endswith(f"/{tag}/{ocr_bundle.ASSET}")
    assert {p.name for p in folder.iterdir()} == ocr_bundle.FILES.keys()
    assert ocr_bundle.install_bundle(tmp_path) == (tag, folder)
    assert len(requests) == 2

    (folder / "color.pdparams").unlink()
    assert ocr_bundle.installed_bundle(tmp_path) is None
    _, repaired = ocr_bundle.install_bundle(tmp_path)
    assert repaired != folder
    assert (repaired / "color.pdparams").is_file()
    assert len(requests) == 4


@pytest.mark.parametrize("bad_archive", [False, True])
def test_rejects_bad_bundle_without_activating_it(tmp_path, monkeypatch, bad_archive):
    content = _archive(extra="../outside.txt" if bad_archive else None)
    published = content if bad_archive else content[::-1]
    _github(monkeypatch, [{"tag_name": "ocr-v1.0.0", "assets": [_asset(published)]}], content)

    with pytest.raises(ValueError, match="unexpected files" if bad_archive else "checksum"):
        ocr_bundle.install_bundle(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_uses_published_checksum_asset_if_digest_is_missing(tmp_path, monkeypatch):
    content = _archive()
    checksum = f"{hashlib.sha256(content).hexdigest()}  {ocr_bundle.ASSET}\n".encode()
    sidecar = {"name": ocr_bundle.ASSET + ".sha256", "state": "uploaded"}
    releases = [{"tag_name": "ocr-v1.0.0", "assets": [_asset(content, digest=False), sidecar]}]
    requests = _github(monkeypatch, releases, content, checksum)
    assert ocr_bundle.install_bundle(tmp_path)[0] == "ocr-v1.0.0"
    assert requests[1].endswith(".sha256")


def test_manual_checkpoint_pairs_take_precedence(tmp_path, monkeypatch):
    from mktracker.detection import name_model

    monkeypatch.setattr(ocr_bundle, "data_dir", lambda: tmp_path / "managed")
    settings = {}
    for key in ("CONFIG", "CHECKPOINT", "COLOR_CONFIG", "COLOR_CHECKPOINT"):
        path = tmp_path / key
        path.touch()
        settings["NAME_OCR_" + key] = str(path)
    monkeypatch.setattr(name_model, "_setting", lambda key: settings.get(key, ""))
    assert not name_model.needs_ocr_bundle()

    content = _archive()
    _github(monkeypatch, [{"tag_name": "ocr-v1.0.0", "assets": [_asset(content)]}], content)
    settings.pop("NAME_OCR_COLOR_CHECKPOINT")
    assert name_model.needs_ocr_bundle()
    _, installed = ocr_bundle.install_bundle()
    dark_config, dark_checkpoint = name_model._checkpoint_paths(False)
    assert dark_config == tmp_path / "CONFIG"
    assert dark_checkpoint == tmp_path / "CHECKPOINT"
    assert name_model._checkpoint_paths(True) == (installed / "color.yml", installed / "color.pdparams")


@pytest.mark.parametrize("offline_on_launch", [False, True], ids=["first-launch", "retry"])
def test_startup_installs_and_attaches_ocr_to_the_existing_live_state(tmp_path, monkeypatch, offline_on_launch):
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication
    from mktracker.detection import name_model
    from mktracker.ui import main_window

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "enumerate_sources", lambda: [])
    monkeypatch.setattr(main_window, "load_api_key", lambda: "")
    monkeypatch.setattr(ocr_bundle, "data_dir", lambda: tmp_path / "managed")
    executable = tmp_path / "python"
    executable.touch()
    (tmp_path / "ppocr").mkdir()
    settings = {"NAME_OCR_PYTHON": str(executable), "NAME_OCR_PADDLEOCR": str(tmp_path)}
    monkeypatch.setattr(name_model, "_setting", lambda key: settings.get(key, ""))
    content = _archive()
    requests = _github(monkeypatch, [{"tag_name": "ocr-v1.0.0", "assets": [_asset(content)]}], content)
    download = ocr_bundle.urlopen

    def offline(*_args, **_kwargs):
        raise URLError("Simulated offline launch")

    if offline_on_launch:
        monkeypatch.setattr(ocr_bundle, "urlopen", offline)

    window = main_window.MainWindow(auto_install_ocr=True)

    def wait_for_install():
        thread = window._ocr_install_thread
        assert thread is not None
        loop = QEventLoop()
        timeout = QTimer()
        timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        thread.finished.connect(loop.quit)
        timeout.start(5000)
        loop.exec()
        timeout.stop()
        assert window._ocr_install_thread is None

    try:
        state = window._state_machine
        preview = state._preview_roster
        assert state._name_model is None
        wait_for_install()
        if offline_on_launch:
            assert ocr_bundle.installed_bundle() is None
            assert window._ocr_setup_btn.isEnabled()
            assert window._ocr_setup_btn.text() == "Retry OCR Download"
            monkeypatch.setattr(ocr_bundle, "urlopen", download)
            window._ocr_setup_btn.click()
            wait_for_install()
        window._live_runner.command(lambda: None).result(timeout=5)
        assert state._name_model is not None
        assert state._color_name_model is not None
        assert state._preview_roster is preview
        assert preview._reader is state._color_name_model
        assert "ocr-v1.0.0" in window._ocr_status.text()
        assert len(requests) == 2
    finally:
        window.close()
        app.processEvents()
