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
never crashes — it just returns confident wrong numbers forever. So the
extracted member's SHA-256 is compared against a pinned, self-measured
``EXPECTED_SHA256`` *before* it is moved into place, and a mismatch is fatal.
Re-running with a valid file already present verifies the checksum and exits
without re-downloading the 288 MB pack.

Two kinds of failure, two opposite responses:

* **Integrity** — we fetched bytes and they are not the pinned model. Fatal.
  Shipping a silently-wrong gender model is worse than shipping none.
* **Availability** — the pack is unreachable, truncated, or lacks the member.
  Warn loudly and exit 0. The Dockerfile chains the three model downloads
  with ``&&``, so exiting non-zero here would break the image for liveness
  and recognition too, and the service is already built to cope: ``app.main``
  warns at startup and ``/v2`` returns 503 while the model is absent. In every
  availability case nothing is left in ``MODEL_DIR``, so the degraded path is
  the one that actually runs.

``GENDER_MODEL_URL`` and ``GENDER_MODEL_SHA256`` override the pair together;
overriding the URL alone would leave the pin guaranteed to mismatch.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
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


def _check_pin_format(pin: str) -> None:
    """Fail loudly if the pinned digest is not a SHA-256 at all.

    A malformed pin can never match, so without this check every download
    looks like a corrupt one: the operator is told the bytes are bad and the
    good file is deleted, and because deletion happens on every attempt,
    re-fetching 288 MB never helps. This has already happened once in this
    script's history -- the pin was committed 63 characters long. Separate
    "the pin is wrong" (a bug here, or a bad GENDER_MODEL_SHA256) from "the
    bytes are wrong" (a bad download), because the two need opposite
    responses.
    """
    try:
        raw = bytes.fromhex(pin)
    except ValueError as exc:
        raise SystemExit(
            f"gender model checksum pin is not valid hex ({exc}): {pin!r}. "
            "This is a bad pin, not a bad download; no file was touched."
        ) from exc
    if len(raw) != 32:
        raise SystemExit(
            f"gender model checksum pin must be 64 hex chars (32 bytes), got "
            f"{len(pin)} chars / {len(raw)} bytes: {pin!r}. This is a bad "
            "pin, not a bad download; no file was touched."
        )


def _verify_or_raise(path: Path, pin: str, *, unlink_on_mismatch: bool) -> None:
    actual = _sha256(path)
    if actual == pin:
        return
    # unlink_on_mismatch distinguishes the two callers. A bad file already in
    # MODEL_DIR must be removed, so that re-running re-downloads instead of
    # re-reporting the same file forever. A bad freshly-extracted member sits
    # in a temp dir that the context manager cleans up anyway, and deleting it
    # early would only obscure the path named in this message.
    if unlink_on_mismatch:
        path.unlink()
    raise SystemExit(
        "gender model checksum mismatch: "
        f"expected {pin}, got {actual} "
        f"({'deleted ' + str(path) if unlink_on_mismatch else 'discarded the download'})"
    )


def _warn_degraded(url: str, reason: str) -> None:
    """Report an availability failure without failing the caller.

    Exiting 0 silently would hide a modelless image until the first 503 in
    production, so the operator has to be told, and told what it costs.
    """
    print(
        f"WARNING: could not obtain the gender model from {url}: {reason}\n"
        f"WARNING: no model was written, so /v2/faces and /v2/faces/check "
        f"will return 503 until one is supplied.\n"
        f"WARNING: set GENDER_MODEL_URL (and GENDER_MODEL_SHA256) to a "
        f"reachable pack containing {MEMBER_NAME} and re-run this script.",
        file=sys.stderr,
    )


def main() -> None:
    pin = os.environ.get("GENDER_MODEL_SHA256", EXPECTED_SHA256)
    # Before anything else, so a malformed pin costs nothing instead of
    # failing at the end of a 288 MB download.
    _check_pin_format(pin)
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
        _verify_or_raise(out_path, pin, unlink_on_mismatch=True)
        print(f"gender model already present and verified: {out_path}")
        return

    print(f"Downloading {url} -> {out_path}")

    with tempfile.TemporaryDirectory(prefix="gender_model_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        zip_path = tmp_dir_path / "pack.zip"
        try:
            urllib.request.urlretrieve(url, zip_path)
        except OSError as exc:
            # URLError and TimeoutError are both OSError subclasses, as is a
            # local write failure -- all of them mean "no pack to work with".
            _warn_degraded(url, str(exc))
            return

        member_path = tmp_dir_path / MEMBER_NAME
        try:
            with zipfile.ZipFile(zip_path) as zf:
                member = next(
                    (n for n in zf.namelist() if Path(n).name == MEMBER_NAME),
                    None,
                )
                if member is None:
                    # The URL resolved and served a valid zip, but not one
                    # holding this model: a misconfigured source, not tampered
                    # weights. Same class as a 404.
                    _warn_degraded(
                        url, f"{MEMBER_NAME} not in pack (members: {zf.namelist()})"
                    )
                    return
                with zf.open(member) as src, member_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        except (zipfile.BadZipFile, OSError) as exc:
            _warn_degraded(url, f"pack is not a readable zip ({exc})")
            return

        # Verify inside the temp dir, so out_path never holds unverified bytes
        # even transiently -- a concurrent startup cannot load a half-checked
        # model, and an interrupted run leaves MODEL_DIR untouched.
        _verify_or_raise(member_path, pin, unlink_on_mismatch=False)

        # move, not replace: the temp dir is often on a different filesystem
        # from MODEL_DIR, where os.replace would raise EXDEV.
        shutil.move(str(member_path), str(out_path))
    # tmp_dir (the zip and any other pack members) is removed by the context
    # manager; nothing but genderage.onnx itself persists in MODEL_DIR.

    print(f"gender model ready: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
