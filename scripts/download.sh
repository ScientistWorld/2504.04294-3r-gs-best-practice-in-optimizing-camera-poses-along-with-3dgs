#!/bin/bash
# Estimated download size: 0 GB additional if /home/user/data/mipnerf360 already exists.
# Disk usage added by prepared exports: roughly 10-50 MB per scene plus an images symlink.

set -euo pipefail

cd /home/user

SCENE_NAME="${1:-bicycle}"
SOURCE_SCENE="/home/user/data/mipnerf360/${SCENE_NAME}"
PREPARED_SCENE="/home/user/data/3rgs_prepared/${SCENE_NAME}_factor4_seed0"

if [ ! -d "$SOURCE_SCENE" ]; then
    echo "Source scene not found: $SOURCE_SCENE"
    echo "This workspace currently expects Mip-NeRF360 to already be available under /home/user/data/mipnerf360."
    exit 1
fi

mkdir -p /home/user/data/3rgs_prepared

python3 /home/user/data/prepare_pseudo_mast3r.py \
    --scene_dir "$SOURCE_SCENE" \
    --output_dir "$PREPARED_SCENE" \
    --factor 4 \
    --seed 0 \
    --rotation_noise_deg 3.0 \
    --translation_noise_std 0.02 \
    --min_pair_matches 24
