# Reproducible, offline-at-runtime image. All versions pinned in requirements.lock.
FROM python:3.13.5-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first (layer cache); wheels only, no source builds.
COPY requirements.lock .
RUN pip install --only-binary=:all: -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

# Default: run the test suite (invariants) then the end-to-end audit + benchmark.
CMD ["sh", "-c", "python -m pytest tests && python -m voiceguard run --calls 20000 --out /app/reports"]
