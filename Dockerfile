# Multi-stage production Dockerfile for ServicePulse AI V2 (React/Vite + FastAPI)
FROM node:22-alpine AS frontend-builder
WORKDIR /app/v2/frontend
COPY v2/frontend/package.json v2/frontend/package-lock.json ./
RUN npm ci
COPY v2/frontend/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
WORKDIR /app

# libgomp1 is required by LightGBM/XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY v2/requirements_v2.txt /app/v2/requirements_v2.txt
RUN pip install --no-cache-dir -r /app/v2/requirements_v2.txt

COPY v2/ /app/v2/
COPY artifacts/closed_loop/ /app/artifacts/closed_loop/
COPY --from=frontend-builder /app/v2/frontend/dist /app/v2/frontend/dist

ENV PYTHONUNBUFFERED=1
EXPOSE 8001

CMD ["sh", "-c", "uvicorn v2.backend.main:app --host 0.0.0.0 --port ${PORT:-8001}"]
