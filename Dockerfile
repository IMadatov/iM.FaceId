FROM node:24-slim AS webbuild

WORKDIR /web

COPY web/package.json web/package-lock.json ./
RUN npm ci

COPY web ./
RUN npm run build

FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download models in their own layer (before app code) so code edits do not re-download.
ENV MODEL_DIR=/app/models \
    LIVENESS_MODEL_PATH=/app/models/liveness/minifasnet_v2.onnx \
    GENDER_MODEL_PATH=/app/models/gender/genderage.onnx \
    PYTHONUNBUFFERED=1

COPY scripts/download_models.py scripts/download_liveness_model.py scripts/download_gender_model.py ./scripts/
RUN python scripts/download_models.py \
    && python scripts/download_liveness_model.py \
    && python scripts/download_gender_model.py

# Web UI assets, copied after the model layer so a web edit does not
# invalidate the model download cache. The /ui mount itself stays off by
# default; only compose or a developer's shell opts in at runtime.
COPY --from=webbuild /web/dist/im-faceid-web/browser /app/web-ui
ENV WEB_UI_DIST=/app/web-ui

COPY app ./app
COPY scripts ./scripts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
