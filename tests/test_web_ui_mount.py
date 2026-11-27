import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app

BASELINE = Path(__file__).parent / "contract" / "openapi_baseline.json"


def test_web_ui_disabled_by_default():
    assert get_settings().web_ui_enabled is False


def test_no_ui_mount_when_flag_off(tmp_path, monkeypatch):
    # dist exists but flag off -> /ui must 404
    monkeypatch.setenv("WEB_UI_ENABLED", "false")
    app = create_app(testing=True)
    assert TestClient(app).get("/ui/").status_code == 404


def test_ui_mounted_when_flag_on(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<html>ui</html>", encoding="utf-8")
    monkeypatch.setenv("WEB_UI_ENABLED", "true")
    monkeypatch.setenv("WEB_UI_DIST", str(tmp_path))
    app = create_app(testing=True)
    r = TestClient(app).get("/ui/")
    assert r.status_code == 200 and "ui" in r.text


def test_ui_enabled_but_dist_missing_does_not_crash(monkeypatch):
    monkeypatch.setenv("WEB_UI_ENABLED", "true")
    monkeypatch.setenv("WEB_UI_DIST", "/nonexistent/path")
    app = create_app(testing=True)  # must not raise
    assert TestClient(app).get("/health").status_code in (200, 503)


def test_openapi_paths_unchanged_with_ui_mounted(monkeypatch, tmp_path):
    # a mount must not add paths to the pinned OpenAPI signature
    (tmp_path / "index.html").write_text("<html>ui</html>", encoding="utf-8")
    monkeypatch.setenv("WEB_UI_ENABLED", "true")
    monkeypatch.setenv("WEB_UI_DIST", str(tmp_path))
    app = create_app(testing=True)
    spec = TestClient(app).get("/openapi.json").json()
    expected = json.loads(BASELINE.read_text())
    assert spec["paths"].keys() == expected["paths"].keys()
    assert "/ui" not in spec["paths"] and "/ui/" not in spec["paths"]
