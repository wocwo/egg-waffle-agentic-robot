# GPU / Isaac Lab container

`docker/Dockerfile` targets **Isaac Lab 2.1.0 + Isaac Sim 5.1.0 + CUDA 12.x**:

```text
nvcr.io/nvidia/isaac-lab:2.1.0
```

## Build

```bash
docker build -f docker/Dockerfile -t egg-waffle-g1d:isaac5.1 .
```

If the NGC tag is not reachable, mirror it internally:

```bash
docker build -f docker/Dockerfile \
  --build-arg ISAAC_LAB_IMAGE=<internal-mirror>/isaac-lab:2.1.0 \
  -t egg-waffle-g1d:isaac5.1 .
```

The build verifies `import isaaclab` and `import torch`; CUDA is checked by the
runtime smoke because Docker build hosts normally have no GPU device.

## Run

```bash
docker run --gpus all --rm -it \
  -e EGG_WAFFLE_ASSETS_ROOT=/workspace \
  -v /data/unitree_ros:/workspace/assets/unitree_ros:ro \
  -v /data/h-map:/workspace/Tasks:ro \
  -v "$PWD/artifacts:/app/artifacts" \
  egg-waffle-g1d:isaac5.1
```

Default command:

```bash
bash scripts/smoke_test_gpu.sh --gpus 1 --num-envs 4
```

It refuses to run without CUDA, Isaac Lab, the G1-D task registration, visible
GPUs, or a valid Clean Reset F/T reading. Local CPU CI should use the host
Python/venv (`bash scripts/run_local_ci.sh`), not this image.
