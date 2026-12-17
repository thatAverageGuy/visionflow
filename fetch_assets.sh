#!/bin/sh
set -eu
manifest="$(cd "$(dirname "$0")" && pwd)/assets.sha256"
asset_dir=${1:-local/assets}
mkdir -p "$asset_dir"
cd "$asset_dir"
fetch() {
    if [ ! -f "$2" ]; then
        curl --fail --location --retry 2 --output "$2.part" "$1"
        mv "$2.part" "$2"
    fi
}
fetch https://upload.wikimedia.org/wikipedia/commons/7/70/Street_traffic.webm street.webm
fetch https://upload.wikimedia.org/wikipedia/commons/d/d2/People_waiting_to_cross_the_street.webm people.webm
fetch 'https://upload.wikimedia.org/wikipedia/commons/5/54/Pedestrian_area_%E2%80%93_during_delivery_time.webm' delivery.webm
fetch 'https://huggingface.co/opencv/object_detection_yolox/resolve/78c368f74ce73ee28fc7a1be418a598c71b58b52/object_detection_yolox_2022nov_int8.onnx' yolox-int8.onnx
sha256sum -c "$manifest"
for clip in street people delivery; do
    if [ ! -f "$clip.avi" ]; then
        ffmpeg -v error -threads 1 -filter_threads 1 -i "$clip.webm" -an \
            -vf 'fps=5,scale=480:-2' -t 12 -threads 1 -c:v mjpeg "$clip.avi"
    fi
done
