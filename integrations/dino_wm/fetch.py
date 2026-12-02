"""Fetch pinned public source and the checksum-verified upstream PushT model."""

from __future__ import annotations

import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from .adapter import ARCHIVE_SHA256, DINO_REVISION, UPSTREAM_REVISION, _sha256

ARCHIVE_URL = "https://osf.io/download/xvzs4/?view_only=a56a296ce3b24cceaf408383a175ce28"
ARCHIVE_BYTES = 953204628


def _source(url: str, path: Path, revision: str):
    if not path.exists():
        subprocess.run(["git", "clone", "--no-checkout", url, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise RuntimeError(f"Cached source at {path} is {actual}, expected {revision}")


def main():
    root = Path(__file__).resolve().parents[2]
    cache = root / ".cache/dino_wm"
    cache.parent.mkdir(parents=True, exist_ok=True)
    _source("https://github.com/gaoyuezhou/dino_wm.git", cache, UPSTREAM_REVISION)
    _source("https://github.com/facebookresearch/dinov2.git", cache / "dinov2_source", DINO_REVISION)
    archive = cache / "outputs.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        count = 0
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response, partial.open("wb") as output:
            while block := response.read(4 * 1024 * 1024):
                output.write(block)
                count += len(block)
                if count > ARCHIVE_BYTES:
                    raise RuntimeError("Upstream archive exceeded its pinned size")
        if partial.stat().st_size != ARCHIVE_BYTES or _sha256(partial) != ARCHIVE_SHA256:
            raise RuntimeError("Downloaded checkpoint archive failed verification")
        partial.rename(archive)
    if archive.stat().st_size != ARCHIVE_BYTES or _sha256(archive) != ARCHIVE_SHA256:
        raise RuntimeError("Cached checkpoint archive failed verification")
    extracted = []
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            if entry.filename.startswith("outputs/pusht/") and not entry.is_dir():
                relative = Path(entry.filename)
                if ".." in relative.parts or relative.is_absolute():
                    raise RuntimeError("Unsafe checkpoint archive path")
                zipped.extract(entry, cache)
                extracted.append(entry.filename)
    print(json.dumps({"verified_archive_sha256": ARCHIVE_SHA256, "extracted": extracted}, indent=2))


if __name__ == "__main__":
    main()
