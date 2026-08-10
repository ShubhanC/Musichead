#!/bin/bash
# Helper script to run the Musichead Docker container with proper volume mounts and GPU access

set -euo pipefail

# Default values
IMAGE_NAME="musichead"
CONTAINER_NAME="musichead_container"
MOUNT_POINT="$(pwd)"
ENV_FILE="$(pwd)/.env"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --image)
            IMAGE_NAME="$2"
            shift 2
            ;;
        --name)
            CONTAINER_NAME="$2"
            shift 2
            ;;
        --mount)
            MOUNT_POINT="$2"
            shift 2
            ;;
        --env)
            ENV_FILE="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [--image IMAGE_NAME] [--name CONTAINER_NAME] [--mount MOUNT_POINT] [--env ENV_FILE] [docker run args...]"
            echo "  --image IMAGE_NAME   Docker image name (default: musichead)"
            echo "  --name CONTAINER_NAME Container name (default: musichead_container)"
            echo "  --mount MOUNT_POINT  Host directory to mount (default: current directory)"
            echo "  --env ENV_FILE       Path to .env file (default: ./ .env)"
            echo "  Any additional arguments are passed to 'docker run'"
            exit 0
            ;;
        *)
            break
            ;;
    esac
done

# Build the docker run command
DOCKER_CMD=(
    docker run
    --gpus all               # Enable GPU support
    --rm                     # Remove container when it exits
    -it                      # Interactive terminal
    --name "$CONTAINER_NAME" # Container name
    -v "$MOUNT_POINT:/app"   # Mount current directory to /app in container
    -v "$ENV_FILE:/app/.env:ro" # Mount .env file as read-only
    "$IMAGE_NAME"            # Image name
    "$@"                     # Any additional arguments passed to docker run
)

# Execute the command
echo "Running: ${DOCKER_CMD[*]}"
"${DOCKER_CMD[@]}"