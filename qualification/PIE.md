# PIE detector recall screen

This experiment uses the native 1920×1080, 30 FPS moving-camera recording
`set01/video_0001` in the PIE development group. The six sampled source
frames (1020–1070, every ten frames) are adjacent observations of a small
number of people and cars. Ground truth comes from the pinned bounding-box
archive and includes per-object occlusion. No test sets were opened.
[PIE annotation format](https://github.com/aras62/PIE/tree/7ffa27bcc9743ae242429bc37bdd886fcdf4ee45/annotations)

At threshold 0.25, match each detector output to at most one same-class
annotated object with IoU at least 0.5. Assignments maximize the number of
matches per frame. Predictions without a labeled match cannot be interpreted
as false positives without exhaustive labels. Report annotated-box recall,
occlusion breakdown, per-frame misses and median detector call duration
after the first sample. This detector-only timing excludes decode,
association, event processing, rendering and persistence.

Compare the original 640-pixel INT8 YOLOX on OpenCV DNN and full-frame
416-pixel FP32 YOLOX Tiny on ONNX Runtime. Tiny's pedestrians were often
too small to recover in the resized input. A diagnostic ablation uses four
overlapping crops on Tiny. Each dimension spans 60% of the full image.
Class-aware NMS joins crops in source coordinates. It uses the same weights,
score threshold, input shape, source frames and annotator boxes as full-frame
Tiny. This changes both object sampling scale and context. Results apply to
the sampled development excerpt.

## Measured result

| Detector configuration | Visible pedestrian boxes | Partially occluded pedestrian boxes | Car boxes | Warmed median call |
| --- | ---: | ---: | ---: | ---: |
| YOLOX INT8 OpenCV, 640 | 2/6 | 0/6 | 22/23 | 1,220.07 ms |
| YOLOX Tiny ORT, 416 | 0/6 | 0/6 | 19/23 | 195.39 ms |
| Four overlapping YOLOX Tiny ORT tiles | 6/6 | 0/6 | 22/23 | 775.96 ms |

The ablation recovered four additional sampled pedestrian boxes over the
original full-frame model and six over full-frame Tiny. The cost was
3.97× Tiny's detector latency, with 36% lower latency than the original.
All three configurations missed the partially occluded pedestrian boxes.
The six visible boxes may contain repeat sightings of the same person.
The small development slice supports the diagnosis that scale matters.
It leaves promotion, generalized pedestrian recall and occlusion handling
open. Confirm on longer independent recordings before adding tiled mode
to the deployed pipeline.

## Reproduce

The installed product and CPU experimental dependency locks are sufficient.
The first FFmpeg HTTP seek hit the safety budget. A range request recovered
the MP4 header, movie index and enough verified consecutive video packets
for the sample. The file below is a sparse local representation of that
exact short excerpt. Its zero-filled holes make it unsuitable for full
video playback or sampling outside the verified interval. The original
licensed source is available from the dataset host. [Video source](https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/set01/video_0001.mp4)

```sh
p=local/production-corpus/pie
url=https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/set01/video_0001.mp4
curl --fail --max-time 30 --max-filesize 64 --range 0-63 -o "$p/first-range.bin" "$url"
curl --fail --max-time 30 --max-filesize 93666 --range 1200442803-1200536468 -o "$p/moov.bin" "$url"
curl --fail --max-time 180 --max-filesize 4030166 --range 68612675-72642840 -o "$p/excerpt-range.bin" "$url"
(
  cd "$p" || exit
  sha256sum -c - <<'HASHES'
7a4bd5fb48f06f8131f7af62b00094c5d20866d8b3d81450e7fa2acc650fad45  first-range.bin
9aedeec7900d77e503ea0876d7dff013c7a566eabe61064182bce0c325da2d08  moov.bin
bc468215771c066aded1d3734ff8659b4d6bc25fbd52f9941fd41013f372ca86  excerpt-range.bin
HASHES
) || exit
cp "$p/first-range.bin" "$p/set01-video-0001-sparse.mp4"
dd if="$p/moov.bin" of="$p/set01-video-0001-sparse.mp4" oflag=seek_bytes seek=1200442803 conv=notrunc
dd if="$p/excerpt-range.bin" of="$p/set01-video-0001-sparse.mp4" oflag=seek_bytes seek=68612675 conv=notrunc
python guard.py --seconds 40 python -m tools.pie_detector_recall \
  "$p/set01-video-0001-sparse.mp4" "$p/annotations.zip" \
  annotations/set01/video_0001_annt.xml 1020 1070 --tiny-tiling \
  --original local/assets/yolox-int8.onnx --tiny local/production-models/yolox-tiny.onnx
```
