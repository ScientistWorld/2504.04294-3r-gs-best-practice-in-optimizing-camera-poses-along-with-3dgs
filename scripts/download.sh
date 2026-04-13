#!/bin/bash
# Estimated download size: 12.6 GB if the Mip-NeRF360 archive must be fetched.
# Disk usage after extraction: roughly 35-40 GB for the full dataset plus 10-50 MB per prepared scene.

set -euo pipefail

cd /home/user

SCENE_NAME="${1:-bicycle}"
DATA_ROOT="/home/user/shared/datasets/mipnerf360"
SOURCE_SCENE="${DATA_ROOT}/${SCENE_NAME}"
PREPARED_SCENE="/home/user/data/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
ARCHIVE_PATH="${DATA_ROOT}/360_v2.zip"
ARCHIVE_URL="http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
RECIPE_PATH="${DATA_ROOT}/download_mipnerf360.sh"
TORCH_CACHE_ROOT="/home/user/shared/hf_cache/torch/hub/checkpoints"
ALEXNET_WEIGHTS="${TORCH_CACHE_ROOT}/alexnet-owt-7be5be79.pth"
ALEXNET_URL="https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"

mkdir -p "$DATA_ROOT"

cat > "$RECIPE_PATH" <<'EOF'
#!/bin/bash
set -euo pipefail
DATA_ROOT="$(cd "$(dirname "$0")" && pwd)"
ARCHIVE_PATH="${DATA_ROOT}/360_v2.zip"
ARCHIVE_URL="http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"

mkdir -p "$DATA_ROOT"
if [ ! -f "$ARCHIVE_PATH" ]; then
    wget -O "$ARCHIVE_PATH" "$ARCHIVE_URL"
fi
unzip -n "$ARCHIVE_PATH" -d "$DATA_ROOT"
EOF
chmod +x "$RECIPE_PATH"

if [ ! -d "$SOURCE_SCENE" ]; then
    if [ ! -f "$ARCHIVE_PATH" ]; then
        echo "Downloading Mip-NeRF360 archive to $ARCHIVE_PATH"
        wget -O "$ARCHIVE_PATH" "$ARCHIVE_URL"
    fi

    echo "Extracting Mip-NeRF360 archive into $DATA_ROOT"
    unzip -n "$ARCHIVE_PATH" -d "$DATA_ROOT"
fi

mkdir -p /home/user/data/3rgs_prepared
mkdir -p "$TORCH_CACHE_ROOT"

if [ ! -f "$ALEXNET_WEIGHTS" ]; then
    echo "Caching LPIPS AlexNet weights to $ALEXNET_WEIGHTS"
    wget -O "$ALEXNET_WEIGHTS" "$ALEXNET_URL"
fi

python3 /home/user/data/prepare_pseudo_mast3r.py \
    --scene_dir "$SOURCE_SCENE" \
    --output_dir "$PREPARED_SCENE" \
    --factor 4 \
    --seed 0 \
    --rotation_noise_deg 3.0 \
    --translation_noise_std 0.02 \
    --min_pair_matches 24
