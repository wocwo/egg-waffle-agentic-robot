# CPU test container

```bash
docker build -f docker/Dockerfile -t egg-waffle-agentic-robot:cpu .
docker run --rm -v "$PWD/artifacts:/app/artifacts" egg-waffle-agentic-robot:cpu
```

The default command runs the exact local acceptance lane:

```bash
bash scripts/run_local_ci.sh
```

This image intentionally contains no CUDA, Isaac Lab, Omniverse or RTX
components. Use the remote GPU image and `scripts/run_remote_pipeline.sh` for
training. The offline 3D renderer uses PIL and FFmpeg, never the RTX viewport.
