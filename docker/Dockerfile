FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-render.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt -r requirements-render.txt

COPY . .
RUN useradd --create-home --uid 10001 waffle \
    && chown -R waffle:waffle /app \
    && chmod +x scripts/*.sh eval/*.py train/*.py
USER waffle

# CPU acceptance lane. For GPU training, build from the CUDA/Isaac base image
# and use scripts/run_remote_pipeline.sh instead.
CMD ["bash", "scripts/run_local_ci.sh"]
