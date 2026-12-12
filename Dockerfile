# python:3.11-slim, pinned by manifest-list digest for reproducible builds.
# Refresh with: docker buildx imagetools inspect python:3.11-slim
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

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
