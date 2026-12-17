# Phase 2 development source and model evidence

## Corpus

| Release | Rights and contents | Use |
| --- | --- | --- |
| [Instrumented Public Building, Zenodo 3451537](https://zenodo.org/records/3451537) | Release API declares CC BY 4.0. The 4,924-byte sample matches publisher MD5 `55055f2cdf8fbbb5f1d1b1d51aba31e7`. CSV has 689 readings across three cameras on one day. | Coordinate-only derivation smoke check. Timing is camera sample time and the shared building is one site. No paired detector footage in the sample. |
| [GICEDCAM, Zenodo 15817431](https://zenodo.org/records/15817431) | Release API declares CC BY 4.0. The 4.87 GB archive contains raw videos and separate processed detections and tracking outputs according to the publisher. | Candidate development footage. Processed predictions require independent verification before any use as reference. Archive unopened. |
| [DhaTraX, Zenodo 22157752](https://zenodo.org/records/22157752) | Release API declares CC BY 4.0. Derived, projected trajectories from three fixed traffic locations. | Candidate trajectory diagnostics if raw video rights and annotation lineage are resolved. No camera footage verified. |
| [Sama Drives California](https://huggingface.co/datasets/SamaAI/sama-drives-california) | Existing CC BY 4.0 development frames and vehicle boxes. | Recall screen, including one exposed night recording. |
| [WILDTRACK paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Chavdarova_WILDTRACK_A_Multi-Camera_CVPR_2018_paper.pdf) | Seven views share a site and simultaneously capture the same crowd. Verify media and labels terms separately. | Candidate occlusion diagnostic. Treat simultaneous views as a shared group. |

The building sample was grouped by camera and day. For cam0, timestamp
order within the camera defines the sample index, and 08:00:00 defines time
zero. The diagnostic vertical segment spans (236, 0) to (236, 1000) in
publisher coordinates. The derivation used adjacent sample indices with a
maximum one-second gap. This deliberately chosen geometry checks the tool
and is unsuitable as an occupancy or counting benchmark. Zone events need
separate geometry and rules for left- and right-censored visits.

## Detector shortlist

| Family | Code evidence | Checkpoint evidence and disposition |
| --- | --- | --- |
| YOLOX Tiny and original | [Apache-2.0 YOLOX repository](https://github.com/Megvii-BaseDetection/YOLOX) | Existing benchmark exports from the [Megvii release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) and [OpenCV Zoo](https://huggingface.co/opencv/object_detection_yolox). Retain as controls. Confirm per-export distribution obligations before packaging. |
| RTMDet Tiny / Small | [MMDetection implementation and training results](https://github.com/open-mmlab/mmdetection/tree/3.x/configs/rtmdet) | Shortlist pending pinned upstream checkpoint terms. The [Qualcomm model card](https://huggingface.co/qualcomm/RTMDet) labels the repository Apache-2.0 and explicitly says it cannot distribute pre-exported assets. |
| RT-DETRv2 R18 | [RT-DETR implementation](https://github.com/lyuwenyu/RT-DETR) and [paper](https://arxiv.org/abs/2407.17140) | [Publisher safetensors card](https://huggingface.co/PekingU/rtdetr_v2_r18vd) declares Apache-2.0 at revision `5650961749fa93567c0d46fc7f43ea4f9e914107`. Shortlist for export and local comparison. |
| PP-YOLOE-S | [PaddleDetection upstream](https://github.com/PaddlePaddle/PaddleDetection) | Candidate subject to release-specific checkpoint terms and export parity. |
| EfficientDet-D0 | [Google AutoML source](https://github.com/google/automl/tree/master/efficientdet) | Candidate comparison if a documented checkpoint and compatible export are available. |
| YOLOv6 | [GPL-3.0 upstream code](https://github.com/meituan/YOLOv6/blob/main/LICENSE) | Checkpoint-specific terms pending. No selection for distribution. |
| Ultralytics YOLOv8 and newer | [Ultralytics terms](https://www.ultralytics.com/license) | Publisher applies AGPL-3.0 or Enterprise licensing to its models. Exclude from the current proprietary shortlist. |

The comparison should preserve source pixels, candidate thresholds and
matching rules across runtimes. YOLOX Tiny at 416 has a 52×52 stride-eight
grid. At 640, the same stride has 80×80 grid cells. More cells may preserve
small-object detail with higher activation and compute cost. RTMDet tests
a convolutional detector with a different backbone and head design.
RT-DETRv2 tests a query decoder with sparse cross-scale interaction and
a different output path. Measure small-object miss rates and memory directly.
A native end-to-end export should include each family's own preprocessing
and postprocessing. Record these explicitly for architecture comparisons.

The RT-DETRv2 R18 safetensors file was downloaded from the pinned revision
and matched upstream LFS SHA-256
`d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115`
at 80,904,640 bytes. Preprocessing and model configs were downloaded at
the same revision. Export and benchmark have not run.

An independent axis-aligned calculation using exact rational arithmetic
matched the four diagnostic building-sample crossings at 4.828,
22.198667, 22.398 and 54.501 seconds relative to 08:00:00. The arbitrary
gate intersects one occupant's sampled positions. The output is
trajectory-derived and receives no credit towards the human-review gates.
