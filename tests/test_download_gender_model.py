"""Behavioural tests for scripts/download_gender_model.py.

These run the script as a subprocess and assert on its exit code, because the
exit code is the entire contract with Docker: the Dockerfile chains the three
model downloads with `&&`, so a non-zero exit from this script fails the whole
image build.

tests/test_docker_contract.py asserts the script is *mentioned* in the
Dockerfile. That is a string check -- it passed while a 404 made the build
impossible. These tests cover what that one cannot.

The real script fetches a ~288 MB zip and extracts genderage.onnx from it, so
every case here builds a tiny local zip and serves it over a file:// URL. No
network, and nothing here downloads the real pack.
"""

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_gender_model.py"

# Port 1 is privileged and never bound by this suite, so a connect here fails
# fast and offline -- no dependence on the network or on DNS.
UNREACHABLE = "http://127.0.0.1:1/buffalo_l.zip"

MEMBER_BYTES = b"pretend this is genderage.onnx"
MEMBER_SHA256 = hashlib.sha256(MEMBER_BYTES).hexdigest()


def _make_pack(tmp_path, member_name="genderage.onnx", payload=MEMBER_BYTES):
    """A minimal zip standing in for buffalo_l.zip, served over file://."""
    pack = tmp_path / "pack.zip"
    with zipfile.ZipFile(pack, "w") as zf:
        # Nested, as in the real pack, to pin that the member is matched on
        # basename rather than on the full archive path.
        zf.writestr(f"buffalo_l/{member_name}", payload)
    return pack.as_uri()


def _run(tmp_path, url, sha256=MEMBER_SHA256):
    env = {
        "PATH": "/usr/bin:/bin",
        "MODEL_DIR": str(tmp_path),
        "GENDER_MODEL_URL": url,
        "GENDER_MODEL_SHA256": sha256,
    }
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _models(tmp_path):
    return sorted(p.name for p in (tmp_path / "gender").glob("*"))


# --- availability failures: warn, exit 0, leave nothing ---------------------


def test_unreachable_url_exits_zero_so_the_image_still_builds(tmp_path):
    # The service is designed to degrade: app/main.py warns at startup and /v2
    # returns 503 when the model is absent. A fatal exit here contradicts that
    # and makes an absent model break the build for liveness and recognition too.
    result = _run(tmp_path, UNREACHABLE)
    assert result.returncode == 0, (
        f"script exited {result.returncode}; this fails `docker build`.\n"
        f"stderr: {result.stderr}"
    )


def test_unreachable_url_warns_loudly(tmp_path):
    result = _run(tmp_path, UNREACHABLE)
    combined = (result.stdout + result.stderr).lower()
    # Exiting 0 silently would hide a modelless image until the first 503 in
    # production. The operator has to be told, and told what it costs.
    assert "warning" in combined
    assert "503" in combined


def test_unreachable_url_leaves_no_partial_file(tmp_path):
    result = _run(tmp_path, UNREACHABLE)
    assert result.returncode == 0
    assert _models(tmp_path) == []


def test_pack_without_the_member_degrades(tmp_path):
    # A zip that resolves and opens but holds no genderage.onnx is a
    # misconfigured source, not tampered weights -- same class as a 404.
    url = _make_pack(tmp_path, member_name="w600k_r50.onnx")
    result = _run(tmp_path, url)
    assert result.returncode == 0, result.stderr
    assert "warning" in (result.stdout + result.stderr).lower()
    assert _models(tmp_path) == []


def test_unreadable_zip_degrades(tmp_path):
    not_a_zip = tmp_path / "pack.zip"
    not_a_zip.write_bytes(b"this is not a zip archive")
    result = _run(tmp_path, not_a_zip.as_uri())
    assert result.returncode == 0, result.stderr
    assert "warning" in (result.stdout + result.stderr).lower()
    assert _models(tmp_path) == []


# --- integrity failures: fatal ---------------------------------------------


def test_checksum_mismatch_is_still_fatal(tmp_path):
    # A download that succeeds but returns the wrong bytes is an integrity
    # failure, not an availability one: it means the URL serves something other
    # than the pinned model. That must stay loud -- degrading silently on a
    # tampered file is how a wrong model ships.
    url = _make_pack(tmp_path, payload=b"wrong weights")
    result = _run(tmp_path, url)
    assert result.returncode != 0
    assert "checksum" in (result.stdout + result.stderr).lower()
    assert _models(tmp_path) == []


def test_malformed_pin_is_fatal_and_touches_nothing(tmp_path):
    # A pin that cannot match must be reported as a bad pin, not as corrupt
    # bytes -- the two need opposite responses, and re-downloading never fixes
    # the former.
    url = _make_pack(tmp_path)
    result = _run(tmp_path, url, sha256="not-a-digest")
    assert result.returncode != 0
    combined = (result.stdout + result.stderr).lower()
    assert "pin" in combined
    assert _models(tmp_path) == []


@pytest.mark.parametrize(
    "pin",
    [
        # The 63-char pin this script actually shipped once. Odd length, so it
        # fails hex decoding rather than the length check -- both branches must
        # report a bad pin.
        "0" * 63,
        # Even length and valid hex, so it reaches the 32-byte check.
        "0" * 62,
    ],
)
def test_bad_pin_is_rejected_before_downloading(tmp_path, pin):
    # The pin check has to run before the fetch, so a bad pin costs nothing
    # instead of failing at the end of a 288 MB download.
    result = _run(tmp_path, UNREACHABLE, sha256=pin)
    assert result.returncode != 0
    combined = (result.stdout + result.stderr).lower()
    assert "pin" in combined
    # Never reached the download, so no availability warning was emitted.
    assert "503" not in combined


# --- success and short-circuit ---------------------------------------------


def test_extracts_the_member_and_verifies_it(tmp_path):
    url = _make_pack(tmp_path)
    result = _run(tmp_path, url)
    assert result.returncode == 0, result.stderr
    # Only the model itself persists: nothing lands under a buffalo_l/
    # directory that FaceAnalysis.get() could later pick up.
    assert _models(tmp_path) == ["genderage.onnx"]
    assert (tmp_path / "gender" / "genderage.onnx").read_bytes() == MEMBER_BYTES


def test_valid_existing_file_short_circuits_the_download(tmp_path):
    # Re-running must not re-fetch 288 MB. Pointing at an unreachable URL
    # proves the fetch never happened.
    out = tmp_path / "gender" / "genderage.onnx"
    out.parent.mkdir(parents=True)
    out.write_bytes(MEMBER_BYTES)
    result = _run(tmp_path, UNREACHABLE)
    assert result.returncode == 0, result.stderr
    assert "already present" in result.stdout.lower()
    assert out.read_bytes() == MEMBER_BYTES


def test_invalid_existing_file_is_fatal_and_deleted(tmp_path):
    # A wrong-bytes gender model still loads and still answers, so it cannot
    # be left in place. Deleting it means a plain re-run recovers.
    out = tmp_path / "gender" / "genderage.onnx"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"stale wrong model")
    result = _run(tmp_path, UNREACHABLE)
    assert result.returncode != 0
    assert "checksum" in (result.stdout + result.stderr).lower()
    assert not out.exists()
