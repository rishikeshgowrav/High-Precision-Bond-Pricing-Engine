# Base image pinned by digest (python 3.12.8-slim-bookworm).
FROM python@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1     PYTHONPATH=/app/src BONDENGINE_DATA_DIR=/app/data

WORKDIR /app

# requirements.lock is exported from uv.lock: every package and hash is pinned.
COPY pyproject.toml uv.lock requirements.lock ./
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.lock

COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY data ./data

RUN useradd --create-home engine && mkdir out && chown engine out
USER engine

CMD ["sh", "scripts/run_all.sh"]
