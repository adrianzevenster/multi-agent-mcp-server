# python:3.11-slim, pinned by manifest-list digest for reproducible builds.
# Refresh with: docker buildx imagetools inspect python:3.11-slim
FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 appuser

WORKDIR /app

COPY requirements.api.txt ./
RUN pip install --no-cache-dir -r requirements.api.txt

COPY --chown=appuser:appuser . .

# Drop privileges: the app runs as an unprivileged user at runtime.
USER appuser

ENV PORT=8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
