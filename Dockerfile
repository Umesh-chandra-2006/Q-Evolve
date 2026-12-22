# Build: docker build -t qevolve .
# Run:   docker run --rm --gpus all qevolve
# CUDA 13.0.3 is the toolkit that torch 2.14.0 depends on. The host needs NVIDIA driver 580 or newer.
FROM nvidia/cuda:13.0.3-base-ubuntu24.04

COPY --from=ghcr.io/astral-sh/uv:0.7.6 /uv /uvx /bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

ENV UV_LINK_MODE=copy
WORKDIR /app

RUN uv python install 3.11
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --group gpu --no-install-project

COPY qevolve qevolve
COPY scripts scripts
COPY tests tests
RUN uv sync --locked --group gpu

ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "scripts/env_report.py"]
