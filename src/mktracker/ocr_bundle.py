"""Install the public, versioned OCR models in the current user's data directory."""
from __future__ import annotations

import hashlib
from itertools import count
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile


REPOSITORY = "n4t3m/mkworld-tracker"
SCHEMA = 1
ASSET = f"mkworld-ocr-v{SCHEMA}.zip"
FILES = {
    "dark.pdparams": 48 * 1024 * 1024,
    "color.pdparams": 48 * 1024 * 1024,
    "dark.yml": 128 * 1024,
    "color.yml": 128 * 1024,
    "characters.txt": 128 * 1024,
}
MAX_ARCHIVE = 96 * 1024 * 1024
MAX_RELEASE_PAGE = 16 * 1024 * 1024
TAG = re.compile(rf"ocr-v{SCHEMA}\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
SHA256 = re.compile(r"[a-f0-9]{64}")


def data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / "MKWorld Tracker" / "ocr"


def installed_bundle(root: Path | None = None) -> tuple[str, Path] | None:
    root = root if root is not None else data_dir()
    try:
        manifest = json.loads((root / "active.json").read_text(encoding="utf-8"))
        tag, directory, sizes = manifest["tag"], manifest["directory"], manifest["sizes"]
        if not TAG.fullmatch(tag) or not re.fullmatch(r"[a-f0-9]{32}", directory):
            return None
        bundle = root / directory
        if all((bundle / name).is_file() and
               0 < sizes[name] == (bundle / name).stat().st_size <= limit
               for name, limit in FILES.items()):
            return tag, bundle
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def _get(url: str):
    request = Request(url, headers={"User-Agent": "MKWorld-Tracker-OCR",
                                    "Accept": "application/vnd.github+json"})
    return urlopen(request, timeout=10)


def _latest_release(interrupted):
    candidates = []
    for page in count(1):
        if interrupted():
            raise InterruptedError
        url = f"https://api.github.com/repos/{REPOSITORY}/releases?per_page=100&page={page}"
        with _get(url) as response:
            payload = response.read(MAX_RELEASE_PAGE + 1)
        if len(payload) > MAX_RELEASE_PAGE:
            raise ValueError("GitHub's OCR release list exceeded its supported size.")
        releases = json.loads(payload)
        if not isinstance(releases, list):
            raise ValueError("GitHub returned an invalid OCR release list.")
        for release in releases:
            tag = release.get("tag_name", "")
            match = TAG.fullmatch(tag)
            if not match or release.get("draft") or release.get("prerelease"):
                continue
            assets = {asset["name"]: asset for asset in release.get("assets", [])
                      if asset.get("state") == "uploaded"}
            if ASSET in assets:
                candidates.append((tuple(map(int, match.groups())), tag, assets))
        if len(releases) < 100:
            break
    if not candidates:
        raise ValueError("GitHub has no compatible OCR bundle.")
    _, tag, assets = max(candidates, key=lambda candidate: candidate[0])
    return tag, assets


def _expected_digest(base: str, assets: dict) -> str:
    digest = (assets[ASSET].get("digest") or "").removeprefix("sha256:")
    if SHA256.fullmatch(digest):
        return digest
    checksum = ASSET + ".sha256"
    if checksum in assets:
        with _get(base + checksum) as response:
            line = response.read(256).decode("ascii").strip().split()
        if len(line) == 2 and line[1] == ASSET and SHA256.fullmatch(line[0]):
            return line[0]
    raise ValueError("GitHub did not provide a valid OCR bundle checksum.")


def _download(archive: Path, url: str, size: int, expected: str, interrupted) -> None:
    digest = hashlib.sha256()
    remaining = size
    with _get(url) as response, archive.open("wb") as output:
        while block := response.read(256 * 1024):
            if interrupted():
                raise InterruptedError
            remaining -= len(block)
            if remaining < 0:
                raise ValueError("The OCR download exceeded its published size.")
            output.write(block)
            digest.update(block)
    if remaining != 0 or digest.hexdigest() != expected:
        raise ValueError("The OCR download failed checksum verification.")


def _extract(archive: Path, destination: Path) -> dict[str, int]:
    with ZipFile(archive) as bundle:
        entries = bundle.infolist()
        sizes = {entry.filename: entry.file_size for entry in entries}
        if (len(entries) != len(FILES) or sizes.keys() != FILES.keys()
                or any(not 0 < size <= FILES[name] for name, size in sizes.items())):
            raise ValueError("The OCR archive contains unexpected files or sizes.")
        destination.mkdir()
        for name in FILES:
            with bundle.open(name) as source, (destination / name).open("wb") as target:
                shutil.copyfileobj(source, target)
    return sizes


def install_bundle(root: Path | None = None, *, interrupted=lambda: False) -> tuple[str, Path]:
    root = root if root is not None else data_dir()
    if installed := installed_bundle(root):
        return installed
    tag, assets = _latest_release(interrupted)
    size = assets[ASSET]["size"]
    if not 0 < size <= MAX_ARCHIVE:
        raise ValueError("The published OCR bundle has an unsupported size.")
    base = f"https://github.com/{REPOSITORY}/releases/download/{tag}/"
    digest = _expected_digest(base, assets)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix="download-") as staging:
        stage = Path(staging)
        archive = stage / ASSET
        _download(archive, base + ASSET, size, digest, interrupted)
        sizes = _extract(archive, stage / "models")
        if interrupted():
            raise InterruptedError
        if installed := installed_bundle(root):
            return installed
        directory = uuid4().hex
        manifest = stage / "active.json"
        manifest.write_text(json.dumps({"tag": tag, "directory": directory, "sizes": sizes}),
                            encoding="utf-8")
        (stage / "models").rename(root / directory)
        manifest.replace(root / "active.json")
    return tag, root / directory
