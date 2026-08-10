# Running Musichead with Docker

This document explains how to build and run the Musichead batch pipeline using Docker, which provides a consistent Linux environment where all dependencies (including essentia-tensorflow) are available. This is particularly useful for Windows 1660 Ti users who want to leverage WSL2 and GPU acceleration without dealing with Windows-specific compatibility issues.

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop) installed on Windows (with WSL2 backend enabled)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed (to enable GPU access inside containers)
- Your Spotify API credentials saved in a `.env` file at the project root (see `docs/setup-engine-machines.md` for the template)

## Building the Docker Image

From the project root directory, run:

```bash
docker build -t musichead .
```

This will create a Docker image named `musichead` based on the `Dockerfile`.

## Running the Batch Pipeline

You can run the container using the provided helper script or directly with `docker run`.

### Using the Helper Script

```bash
# Make the script executable (first time only)
chmod +x docker-run.sh

# Run with default settings (current directory mounted, .env file mounted read-only)
./docker-run.sh python -m batch.run --playlists "spotify:playlist:4E0uHZYTeyablDcenbJ4De" --limit 5 --device cuda
```

### Direct Docker Run Command

```bash
docker run --gpus all -it --rm \
  -v "$(pwd):/app" \
  -v "$(pwd)/.env:/app/.env:ro" \
  musichead \
  python -m batch.run --playlists "spotify:playlist:4E0uHZYTeyablDcenbJ4De" --limit 5 --device cuda
```

### Explanation of Key Flags

- `--gpus all`: Enables access to all NVIDIA GPUs on the host (requires NVIDIA Container Toolkit)
- `-it`: Runs the container in interactive mode with a TTY
- `--rm`: Automatically removes the container when it exits (keeps your system clean)
- `-v "$(pwd):/app"`: Mounts your current directory (containing the source code) to `/app` inside the container
- `-v "$(pwd)/.env:/app/.env:ro"`: Mounts your `.env` file as read-only inside the container (so the container can read your Spotify credentials but cannot modify the file)
- `musichead`: The name of the Docker image to run
- `python -m batch.run ...`: The command to execute inside the container (same as you would run natively)

## Volume Mounts for Persistent Data

If you want to keep certain files between container runs (like your output CSV or manifest files), you can mount specific directories:

```bash
# Example: keep output files in a local 'output' directory
mkdir -p output
docker run --gpus all -it --rm \
  -v "$(pwd):/app" \
  -v "$(pwd)/.env:/app/.env:ro" \
  -v "$(pwd)/output:/app/output" \
  musichead \
  python -m batch.run --playlists "spotify:playlist:4E0uHZYTeyablDcenbJ4De" --limit 5 --device cuda \
  --output /app/output/music_features_v2.csv
```

## Notes

1. **First run may take time**: Building the Docker image and downloading dependencies can take several minutes the first time.
2. **GPU verification**: Inside the container, you can verify GPU access with:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   This should print `True` if the NVIDIA Container Toolkit is set up correctly.
3. **File permissions**: Files created inside the container will be owned by the container's user (UID 1000). When using volume mounts, these files will appear on your host with that ownership. If you encounter permission issues, you may need to adjust ownership on the host side.
4. **Updating the container**: If you change the source code or dependencies, you'll need to rebuild the image:
   ```bash
   docker build -t musichead .
   ```
5. **Alternative base images**: The Dockerfile uses `python:3.11-slim` as a base. If you encounter issues with specific system dependencies, you may need to adjust the base image or add additional system packages.

## Troubleshooting

- **"docker: permission denied while trying to connect to the Docker daemon"**: Make sure your user is in the `docker` group (requires logout/login after adding).
- **"could not select device driver "" with capabilities: [[gpu]]"**: Ensure the NVIDIA Container Toolkit is installed and that you're using `--gpus all`.
- **"module not found" errors for essentia-tensorflow or other Python packages**: Verify that the image was built successfully and that you're running the latest version (rebuild if you changed requirements).
- **"libGL error: failed to load driver: swrast"**: This can sometimes occur in headless environments; the dependencies in the Dockerfile should avoid this, but you may need to add additional Mesa libraries if using GUI tools inside the container (not needed for the batch pipeline).

## Related Documentation

- See `docs/setup-engine-machines.md` for information about running the pipeline natively on Windows 1660 Ti or the H200 GPU cluster.
- See `batch/` directory for the source code of the Redis-free batch pipeline.