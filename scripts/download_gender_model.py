"""Download genderage.onnx from the official InsightFace buffalo_l release pack.

Fetches the ``buffalo_l.zip`` pack from InsightFace's own GitHub release
(the same ``model-zoo`` release tag ``insightface.utils.storage`` uses for
``buffalo_sc``), extracts only ``genderage.onnx`` into
``MODEL_DIR/gender/genderage.onnx``, and discards the rest of the pack.

The pack is ~288 MB for a 1.3 MB file; that cost is accepted deliberately in
exchange for pulling the weights from upstream rather than a third-party
mirror. After extraction the zip and any other pack members are deleted so
``models/gender/`` holds only ``genderage.onnx`` — and, critically, nothing
lands under a ``models/buffalo_l/`` (or similar) directory that
``FaceAnalysis.get()`` could later pick up and run against every request.

Unlike ``download_liveness_model.py``, a wrong-but-loadable gender model
never crashes — it just returns confident wrong numbers forever. So after
download this script computes the SHA-256 of ``genderage.onnx`` and compares
it against a pinned, self-measured ``EXPECTED_SHA256``. On mismatch it
deletes the file and exits non-zero naming both digests. Re-running with a
valid file already present verifies the checksum and exits without
re-downloading the 288 MB pack.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_URL = (
    "https://github.com/deepinsight/insightface/releases/download/"
    "model-zoo/buffalo_l.zip"
)

# Measured with hashlib from the genderage.onnx member of the buffalo_l.zip
# actually fetched from DEFAULT_URL above (pack 288,621,354 bytes; member
# 1,322,532 bytes). Pins reproducibility of *our* download, not third-party
# authenticity.
EXPECTED_SHA256 = (
    "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb"
)

MEMBER_NAME = "genderage.onnx"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_pin_format() -> None:
    """Fail loudly if the pinned digest is not a SHA-256 at all.

    A malformed pin can never match, so without this check every download
    looks like a corrupt one: the operator is told the bytes are bad and the
    good file is deleted, and because deletion happens on every attempt,
    re-fetching 288 MB never helps. This has already happened once in this
    script's history -- the pin was committed 63 characters long. Separate
    "the pin is wrong" (a bug here) from "the bytes are wrong" (a bad
    download), because the two need opposite responses.
    """
    try:
        raw = bytes.fromhex(EXPECTED_SHA256)
    except ValueError as exc:
        raise SystemExit(
            f"EXPECTED_SHA256 is not valid hex ({exc}): {EXPECTED_SHA256!r}. "
            "This is a bug in this script, not a bad download; no file was "
            "touched."
        ) from exc
    if len(raw) != 32:
        raise SystemExit(
            f"EXPECTED_SHA256 must be 64 hex chars (32 bytes), got "
            f"{len(EXPECTED_SHA256)} chars / {len(raw)} bytes: "
            f"{EXPECTED_SHA256!r}. This is a bug in this script, not a bad "
            "download; no file was touched."
        )


def _verify_or_raise(out_path: Path) -> None:
    _check_pin_format()
    actual = _sha256(out_path)
    if actual != EXPECTED_SHA256:
        out_path.unlink()
        raise SystemExit(
            "gender model checksum mismatch: "
            f"expected {EXPECTED_SHA256}, got {actual} "
            f"(deleted {out_path})"
        )


def main() -> None:
    # Before anything else, so a malformed pin costs nothing instead of
    # failing at the end of a 288 MB download.
    _check_pin_format()
    model_dir = Path(os.environ.get("MODEL_DIR", "./models"))
    out_dir = model_dir / "gender"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "genderage.onnx"
    url = os.environ.get("GENDER_MODEL_URL", DEFAULT_URL)

    if out_path.is_file():
        # A valid file short-circuits the 288 MB fetch. An invalid one is a
        # loud failure, not a silent re-download: a gender model that is the
        # wrong bytes still loads and still answers, so the operator has to
        # be told. The file is deleted, so simply re-running downloads afresh.
        _verify_or_raise(out_path)
        print(f"gender model already present and verified: {out_path}")
        return

    print(f"Downloading {url} -> {out_path}")

    with tempfile.TemporaryDirectory(prefix="gender_model_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        zip_path = tmp_dir_path / "pack.zip"
        urllib.request.urlretrieve(url, zip_path)

        with zipfile.ZipFile(zip_path) as zf:
            member = next(
                (n for n in zf.namelist() if Path(n).name == MEMBER_NAME),
                None,
            )
            if member is None:
                raise SystemExit(
                    f"{MEMBER_NAME} not found in pack {url} "
                    f"(members: {zf.namelist()})"
                )
            with zf.open(member) as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    # tmp_dir (zip + any other extracted members) is removed by the context
    # manager; nothing but genderage.onnx itself persists in MODEL_DIR.

    _verify_or_raise(out_path)
    print(f"gender model ready: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
