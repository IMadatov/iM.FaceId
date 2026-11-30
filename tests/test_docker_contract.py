from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dockerignore_excludes_heavy_local_paths():
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".venv", ".git", "tests", "graphify-out", ".worktrees", "models"):
        assert pattern in text, f"missing {pattern!r} in .dockerignore"


def test_dockerfile_bakes_models_and_runs_uvicorn():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "MODEL_DIR=/app/models" in text
    assert "scripts/download_models.py" in text
    assert "scripts/download_liveness_model.py" in text
    assert "scripts/download_gender_model.py" in text
    assert "uvicorn" in text
    assert "0.0.0.0" in text
    assert "8000" in text
    # Models must be downloaded before COPY app so code edits keep the model layer cached.
    download_at = text.index("download_models.py")
    copy_app_at = text.index("COPY app")
    assert download_at < copy_app_at


def test_compose_api_and_qdrant_limits_and_env():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "api:" in text
    assert "qdrant:" in text
    assert "postgres:" not in text
    assert "postgres_data:" not in text
    assert "mem_limit: 4g" in text
    assert 'cpus: "4.0"' in text or "cpus: '4.0'" in text
    assert "mem_limit: 2g" in text
    assert 'cpus: "1.0"' in text or "cpus: '1.0'" in text
    assert "QDRANT_URL=http://qdrant:6333" in text or "QDRANT_URL: http://qdrant:6333" in text
    assert "env_file:" in text
    assert ".env" in text
    assert "host.docker.internal:host-gateway" in text
    assert "DATABASE_URL:" not in text  # comes from .env (host Postgres)
    assert "MODEL_DIR=/app/models" in text or "MODEL_DIR: /app/models" in text
    assert "LIVENESS_MODEL_PATH=/app/models/liveness/minifasnet_v2.onnx" in text or (
        "LIVENESS_MODEL_PATH: /app/models/liveness/minifasnet_v2.onnx" in text
    )
    assert "GENDER_MODEL_PATH=/app/models/gender/genderage.onnx" in text or (
        "GENDER_MODEL_PATH: /app/models/gender/genderage.onnx" in text
    )
    assert "condition: service_healthy" in text
    assert "127.0.0.1:6333:6333" in text
    assert "127.0.0.1:6334:6334" in text
    assert '"6333:6333"' not in text and "'6333:6333'" not in text
    assert "restart: unless-stopped" in text


def test_compose_gpu_profile_api_gpu_service():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "api-gpu:" in text
    assert "profiles:" in text
    assert "gpu" in text
    assert "Dockerfile.gpu" in text
    assert "FACE_DEVICE: ${FACE_DEVICE:-auto}" in text
    assert "gpus:" in text or "nvidia" in text.lower()


def test_dockerfile_gpu_uses_onnxruntime_gpu():
    text = (ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")
    assert "requirements-gpu.txt" in text
    assert "python3.11 -m venv /opt/venv" in text
    assert "ENV PATH=/opt/venv/bin:$PATH" in text
    assert "ln -sf" not in text
    req = (ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
    assert "onnxruntime-gpu" in req
    assert "onnxruntime>=" not in req.replace("onnxruntime-gpu", "")
    assert "download_models.py" in text
    assert "uvicorn" in text


def test_dockerfiles_build_and_copy_the_web_ui():
    for name in ("Dockerfile", "Dockerfile.gpu"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "AS webbuild" in text, f"{name} has no node build stage"
        assert "npm" in text
        assert "--from=webbuild" in text
        # UI assets must be copied after the model layer so a web edit
        # does not invalidate the model download cache.
        assert text.index("download_models.py") < text.index("--from=webbuild")
        # The image must never ship with the UI mount enabled: compose
        # publishes 8000:8000 on all interfaces and the Jenkinsfile deploys
        # this same image. WEB_UI_ENABLED must stay a runtime-only opt-in.
        assert "WEB_UI_ENABLED" not in text


def test_dockerignore_excludes_web_build_artifacts():
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in ("web/node_modules", "web/dist"):
        assert pattern in text
