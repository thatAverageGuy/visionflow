# Sama Drives California vehicle detection screen

[Sama Drives California](https://huggingface.co/datasets/SamaAI/sama-drives-california)
provides human-annotated dashboard camera frames under CC BY 4.0. This
development screen uses the viewer release at
`5aad23e6089ca8a5a1ab0805cdb2aef272cca3df`. Six frames are selected at
each of offsets 0, 4000, 8000, 12000, 16000, 20000 and 24000. Each block
belongs to a different recording. The frames within blocks are correlated.
All seven recordings are exposed development groups. Preserve the recording
prefix when assigning any future split.

The matched categories are car and SUV as COCO car, and truck as COCO truck.
Van annotations are excluded because the mapping to COCO is ambiguous.
Use detector score threshold 0.25 and maximum-cardinality one-to-one
same-class matches at IoU 0.50. Unmatched detector outputs are outside the
recall calculation. The sample was chosen before prediction. The experiment
does not estimate AP, counting quality, or independent night performance.
Detector wall time includes preprocessing, inference and postprocessing.

```sh
p=local/production-corpus/sama
mkdir -p "$p"
for offset in 0 4000 8000 12000 16000 20000 24000; do
  curl -fsSG --max-time 30 https://datasets-server.huggingface.co/rows \
    --data-urlencode dataset=SamaAI/sama-drives-california \
    -d config=default -d split=train -d offset="$offset" -d length=6 \
    > "$p/rows-$offset.json" || exit
done
python -m tools.sama_recall "$p" > "$p/manifest.json"
python guard.py --seconds 95 python -m tools.sama_recall "$p" \
  --original local/assets/yolox-int8.onnx \
  --tiny local/production-models/yolox-tiny.onnx > "$p/comparison.guard.log"
```

The unmodified dataset responses, image bytes and generated SHA-256 manifest
are kept locally. Viewer URLs expire. Repeat the row requests before
downloading again and compare the JPEG checksums with the frozen manifest.
