# GPU training / Isaac Sim image.
#
# Base image: Isaac Lab 2.1.0 on Isaac Sim 5.1.0, CUDA 12.x.
# Access requires an NVIDIA NGC account and acceptance of the NVIDIA license.
# If the tag is not available in your region, mirror it internally and pass
#   --build-arg ISAAC_LAB_IMAGE=<your-internal-mirror>
#
# Build:
#   docker build -f docker/Dockerfile -t egg-waffle-g1d:isaac5.1 .
#
# Run (5 x RTX 4090, one skill per GPU):
#   docker run --gpus all --rm -it \
#     -e EGG_WAFFLE_ASSETS_ROOT=/workspace \
#     -v /data/unitree_ros:/workspace/assets/unitree_ros:ro \
#     -v /data/h-map:/workspace/Tasks:ro \
#     -v "$PWD/artifacts:/app/artifacts" \
#     egg-waffle-g1d:isaac5.1
ARG ISAAC_LAB_IMAGE=nvcr.io/nvidia/isaac-lab:2.1.0
FROM ${ISAAC_LAB_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    ACCEPT_EULA=Y \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    EGG_WAFFLE_ASSETS_ROOT=/workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git curl libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-gpu.txt requirements-render.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt -r requirements-gpu.txt -r requirements-render.txt

COPY . .
RUN chmod +x scripts/*.sh eval/*.py train/*.py \
    && python -c "import isaaclab, torch; print('isaaclab/torch imports OK; CUDA is verified at runtime')"

# Default: strict GPU smoke. It refuses to run without CUDA/Isaac/4-env task.
CMD ["bash", "scripts/smoke_test_gpu.sh"]
