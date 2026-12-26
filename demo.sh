#!/bin/sh
# One command from a clone to a live demo. Needs Docker with Compose and curl.
#   ./demo.sh               start the demo
#   ./demo.sh --search      also enable search by description (600 MB more)
#   ./demo.sh --verify      score counting on the demo clip against its labels
#   ./demo.sh --stop        stop and delete the demo's data
set -eu
cd "$(dirname "$0")"
files=$PWD/local/demo
mkdir -p "$files/models"
export DEMO_FILES="$files"
compose() { docker compose -f deploy/compose.yaml "$@"; }

if [ "${1:-}" = --stop ]; then
    compose down --volumes
    exit 0
fi

fetch() {  # url, file, sha256
    if [ ! -f "$files/$2" ]; then
        curl --fail --location --retry 3 --output "$files/$2.part" "$1"
        mv "$files/$2.part" "$files/$2"
    fi
    echo "$3  $files/$2" | sha256sum -c - >/dev/null
}
inside() {  # run a command in the image, writing as you
    docker run --rm --user "$(id -u):$(id -g)" -v "$files:/demo" -v "$PWD:/source:ro" -w /source "$@"
}

# Footage: Zenodo 18195750 (CC BY 4.0). Model: YOLOX-Tiny (Apache-2.0).
fetch https://zenodo.org/api/records/18195750/files/Vehicle_Tracking.zip/content Vehicle_Tracking.zip \
    7fdfb05a02900402670310e4525575c55dfe39e8961e60e3c4533ca3fe16d89f
fetch https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx models/yolox-tiny.onnx \
    427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7

docker build --quiet --tag visionflow:demo . >/dev/null
[ -d "$files/VNTraffic" ] || inside --entrypoint python visionflow:demo -m zipfile -e /demo/Vehicle_Tracking.zip /demo

if [ "${1:-}" = --verify ]; then
    rm -rf "$files/verified"
    inside --entrypoint python visionflow:demo -m tools.track_vehicles /demo/VNTraffic /demo/verified \
        --setup secondary --models /demo/models --runtime ort
    exit 0
fi

[ -f "$files/camera.mp4" ] || inside --entrypoint ffmpeg visionflow:demo -nostdin -v error \
    -i /demo/VNTraffic/VNTraffic_Original-video.mp4 -an -vf fps=10,scale=1280:-2 \
    -c:v libx264 -preset veryfast -g 10 -bf 0 -pix_fmt yuv420p /demo/camera.mp4

if [ "${1:-}" = --search ]; then
    mkdir -p "$files/clip"
    clip=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main
    fetch $clip/tokenizer.json clip/tokenizer.json f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd
    fetch $clip/onnx/text_model.onnx clip/text_model.onnx 3f6571f5bad13a97c469c1622e1cfc4d9aef78b79fdbfcff804ca357bfada8cc
    fetch $clip/onnx/vision_model.onnx clip/vision_model.onnx fd6e1402a588279d1723c7534d4bcba5bc0b14b47dfab0e46f8c47b8270d7d40
    export SEARCH_OPTION=--search-model=/demo/clip
fi

# A new sign-in for this run; it is printed once below and stored only as a hash.
DEMO_PASSWORD=$(od -An -N9 -tx1 /dev/urandom | tr -d ' \n')
export DEMO_PASSWORD
compose down >/dev/null 2>&1 || true
printf '%s\n' "$DEMO_PASSWORD" | compose run --rm --no-deps -T visionflow user admin --workspace /data >/dev/null
compose up -d --wait visionflow
compose up -d console
compose exec -T -e DEMO_PASSWORD visionflow python - < deploy/setup_demo.py
echo "Console: http://127.0.0.1:${CONSOLE_PORT:-8100}  name: admin  password: $DEMO_PASSWORD"
