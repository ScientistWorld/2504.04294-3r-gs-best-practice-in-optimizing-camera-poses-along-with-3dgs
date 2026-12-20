#!/bin/bash
# Fetch everything the gym needs from public sources. Run on a machine with
# internet (compute nodes have none). No arguments.
#
# Downloads (to a staging folder that is deleted at the end):
#   ~2.1 GB  official 3R-GS release of the MASt3R-SfM initialisations for
#            Mip-NeRF360 (Google Drive, linked from the 3R-GS repository)
#   ~12.5 GB public Mip-NeRF360 dataset (360_v2.zip); only bicycle/images_4
#            and bicycle/sparse are extracted
#   233 MB   AlexNet weights used by LPIPS (download.pytorch.org)
# Keeps (~0.8 GB):
#   data/downloads/bicycle/   the method-visible scene (data/prepare_scene.py):
#                             169 training images, MASt3R-SfM bundle,
#                             images_train.txt, intrinsics.json
#   data/downloads/torch/     LPIPS backbone cache
# eval/{train,test}/assets/ are committed; they are rebuilt from the same two
# archives (by eval/*/build_assets.py) only if they are missing.
set -euo pipefail
cd /home/user

D=/home/user/data/downloads
STAGE="$D/_staging"
SCENE="$D/bicycle"
OFFICIAL_URL="https://drive.usercontent.google.com/download?id=1gp0SgG5dGgXKXcFwykjTwlns7TiiOR8y&export=download&confirm=t"
RAW_URL="http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
ALEXNET_URL="https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
ALEXNET_SHA256=7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02
ALEXNET="$D/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"

need_scene=0
if [ ! -f "$SCENE/images_train.txt" ] || [ ! -f "$SCENE/mast3r/camera_poses.npy" ] \
   || [ "$(ls "$SCENE/images_4" 2>/dev/null | wc -l)" -ne 169 ]; then
    need_scene=1
fi
need_assets=0
for s in test train; do
    [ -f "/home/user/eval/$s/assets/answer_key.json" ] || need_assets=1
done

if [ "$need_scene" = 1 ] || [ "$need_assets" = 1 ]; then
    rm -rf "$STAGE"
    mkdir -p "$STAGE/official" "$STAGE/raw"
    echo "[download] official 3R-GS MASt3R-SfM release"
    curl -L --fail "$OFFICIAL_URL" -o "$STAGE/MipNeRF360.tar.gz"
    tar -xzf "$STAGE/MipNeRF360.tar.gz" -C "$STAGE/official" --wildcards 'MipNeRF360/bicycle/*'
    rm -f "$STAGE/MipNeRF360.tar.gz"
    echo "[download] Mip-NeRF360 (360_v2.zip)"
    curl -L --fail "$RAW_URL" -o "$STAGE/360_v2.zip"
    unzip -q "$STAGE/360_v2.zip" 'bicycle/images_4/*' 'bicycle/sparse/*' -d "$STAGE/raw"
    rm -f "$STAGE/360_v2.zip"

    OFFICIAL_SCENE="$STAGE/official/MipNeRF360/bicycle"
    RAW_SCENE="$STAGE/raw/bicycle"
    if [ "$need_scene" = 1 ]; then
        python3 -I /home/user/data/prepare_scene.py \
            --official_scene "$OFFICIAL_SCENE" --raw_scene "$RAW_SCENE" --out "$SCENE"
    fi
    if [ "$need_assets" = 1 ]; then
        python3 -I /home/user/eval/test/build_assets.py --official_scene "$OFFICIAL_SCENE" --raw_scene "$RAW_SCENE"
        python3 -I /home/user/eval/train/build_assets.py --official_scene "$OFFICIAL_SCENE" --raw_scene "$RAW_SCENE"
    fi
    rm -rf "$STAGE"
fi

mkdir -p "$(dirname "$ALEXNET")"
if [ ! -f "$ALEXNET" ] || [ "$(sha256sum "$ALEXNET" | cut -d' ' -f1)" != "$ALEXNET_SHA256" ]; then
    echo "[download] LPIPS AlexNet weights"
    curl -L --fail "$ALEXNET_URL" -o "$ALEXNET.part"
    [ "$(sha256sum "$ALEXNET.part" | cut -d' ' -f1)" = "$ALEXNET_SHA256" ] || { echo "alexnet sha256 mismatch" >&2; exit 1; }
    mv "$ALEXNET.part" "$ALEXNET"
fi
echo "[download] ready: $SCENE ($(ls "$SCENE/images_4" | wc -l) training images), $ALEXNET"
