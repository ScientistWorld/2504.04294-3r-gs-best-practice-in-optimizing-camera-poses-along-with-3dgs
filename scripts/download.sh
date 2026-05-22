#!/bin/bash
# Estimated download size:
#   - 2.1 GB for the official 3R-GS MASt3R-SfM Mip-NeRF360 release archive
#   - 12.6 GB more only if the raw Mip-NeRF360 archive must be fetched for pseudo preparation fallback
# Disk usage after extraction: roughly 35-40 GB for the full dataset plus 10-50 MB per prepared scene.

set -euo pipefail

cd /home/user

SCENE_NAME="${1:-bicycle}"
DATA_ROOT="/home/user/data/downloads/mipnerf360_official"
SOURCE_SCENE="${DATA_ROOT}/${SCENE_NAME}"
PREPARED_SCENE="/home/user/data/downloads/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
RAW_DATA_ROOT="/home/user/data/downloads/mipnerf360"
RAW_SCENE="${RAW_DATA_ROOT}/${SCENE_NAME}"
ARCHIVE_PATH="${RAW_DATA_ROOT}/360_v2.zip"
ARCHIVE_URL="http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
OFFICIAL_ARCHIVE_PATH="${DATA_ROOT}/MipNeRF360.tar.gz"
OFFICIAL_ARCHIVE_URL="https://drive.usercontent.google.com/download?id=1gp0SgG5dGgXKXcFwykjTwlns7TiiOR8y&export=download&confirm=t"
RECIPE_PATH="${DATA_ROOT}/download_mipnerf360.sh"
TORCH_HOME="/home/user/data/downloads/torch"
TORCH_CACHE_ROOT="${TORCH_HOME}/hub/checkpoints"
ALEXNET_WEIGHTS="${TORCH_CACHE_ROOT}/alexnet-owt-7be5be79.pth"
ALEXNET_URL="https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
DOWNLOAD_OFFICIAL_MAST3R="${DOWNLOAD_OFFICIAL_MAST3R:-1}"
PREPARE_PSEUDO_IF_NEEDED="${PREPARE_PSEUDO_IF_NEEDED:-1}"

ensure_raw_archive() {
    if [ ! -f "$ARCHIVE_PATH" ]; then
        echo "Downloading Mip-NeRF360 archive to $ARCHIVE_PATH"
        wget -O "$ARCHIVE_PATH" "$ARCHIVE_URL"
    fi

    echo "Extracting Mip-NeRF360 archive into $RAW_DATA_ROOT"
    mkdir -p "$RAW_DATA_ROOT"
    unzip -n "$ARCHIVE_PATH" -d "$RAW_DATA_ROOT"
}

link_raw_assets_into_official_scene() {
    local scene_dir="$1"
    local raw_scene_dir="$2"
    for path_name in images images_2 images_4 images_8 sparse poses_bounds.npy; do
        if [ -e "$raw_scene_dir/$path_name" ]; then
            if [ -L "$scene_dir/$path_name" ] || [ ! -e "$scene_dir/$path_name" ]; then
                ln -sfn "$raw_scene_dir/$path_name" "$scene_dir/$path_name"
            fi
        fi
    done
}

mkdir -p "$DATA_ROOT" "$RAW_DATA_ROOT"

cat > "$RECIPE_PATH" <<'EOF'
#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RAW_DATA_ROOT="${SCRIPT_DIR}/../mipnerf360"
ARCHIVE_PATH="${RAW_DATA_ROOT}/360_v2.zip"
ARCHIVE_URL="http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"

mkdir -p "$RAW_DATA_ROOT"
if [ ! -f "$ARCHIVE_PATH" ]; then
    wget -O "$ARCHIVE_PATH" "$ARCHIVE_URL"
fi
unzip -n "$ARCHIVE_PATH" -d "$RAW_DATA_ROOT"
EOF
chmod +x "$RECIPE_PATH"

if [ "$DOWNLOAD_OFFICIAL_MAST3R" = "1" ] && [ ! -d "$SOURCE_SCENE/mast3r" ]; then
    if [ ! -f "$OFFICIAL_ARCHIVE_PATH" ]; then
        echo "Downloading official 3R-GS MASt3R-SfM archive to $OFFICIAL_ARCHIVE_PATH"
        curl -L "$OFFICIAL_ARCHIVE_URL" -o "$OFFICIAL_ARCHIVE_PATH"
    fi

    echo "Extracting official 3R-GS MASt3R-SfM archive into $DATA_ROOT"
    tar -xzf "$OFFICIAL_ARCHIVE_PATH" --strip-components=1 -C "$DATA_ROOT"
fi

if [ -d "$SOURCE_SCENE/mast3r" ] && [ ! -d "$RAW_SCENE" ]; then
    ensure_raw_archive
fi

if [ -d "$SOURCE_SCENE/mast3r" ] && [ -d "$RAW_SCENE" ]; then
    link_raw_assets_into_official_scene "$SOURCE_SCENE" "$RAW_SCENE"
fi

if [ ! -d "$SOURCE_SCENE" ] && [ "$PREPARE_PSEUDO_IF_NEEDED" = "1" ]; then
    ensure_raw_archive
fi

mkdir -p "$TORCH_CACHE_ROOT"

if [ ! -f "$ALEXNET_WEIGHTS" ]; then
    echo "Caching LPIPS AlexNet weights to $ALEXNET_WEIGHTS"
    wget -O "$ALEXNET_WEIGHTS" "$ALEXNET_URL"
fi

if [ ! -d "$SOURCE_SCENE/mast3r" ] && [ "$PREPARE_PSEUDO_IF_NEEDED" = "1" ]; then
    SOURCE_SCENE="$RAW_SCENE"
    python3 /home/user/data/prepare_pseudo_mast3r.py \
        --scene_dir "$SOURCE_SCENE" \
        --output_dir "$PREPARED_SCENE" \
        --factor 4 \
        --seed 0 \
        --rotation_noise_deg 3.0 \
        --translation_noise_std 0.02 \
        --min_pair_matches 24
fi
