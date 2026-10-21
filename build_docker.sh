#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAG="rsw-mtsc:tf-25.02"

docker build -t "$IMAGE_TAG" - < "$SCRIPT_DIR/Dockerfile"

echo ""
echo "Image $IMAGE_TAG built successfully."
echo "Archive:"
echo "  docker save $IMAGE_TAG -o $SCRIPT_DIR/rsw-mtsc-tf-25.02.tar"
