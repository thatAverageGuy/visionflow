# Third-party material

No dataset or model weight is stored in this repository. Scripts download them.
The only footage is the demo video, cut from three openly licensed clips
([credits](docs/media/README.md)). Small hand or AI labels made against public footage are included.

| Material | Used for | Licence |
| --- | --- | --- |
| YOLOX (OpenCV Zoo and Megvii exports) | detection | Apache-2.0 |
| CLIP ViT-B/32 (Xenova ONNX export of OpenAI CLIP) | search by description | MIT |
| OSNet person re-identification weights | optional relinking | code MIT; weights trained on research-only data |
| Vehicle Tracking Dataset, Zenodo 18195750 | demo, vehicle counting | CC BY 4.0 |
| SVMOT, Zenodo 19468203 | alert rules, search | CC BY-NC 4.0 |
| MOTChallenge sequences | tracking and counting evaluation | CC BY-NC-SA 3.0 |
| PIE annotations and clips | tracking evaluation | MIT annotations |
| Wikimedia Commons clips | early fixtures | see [DATA.md](DATA.md) |
| Three Wikimedia Commons clips (CC0 1.0, CC BY 3.0) | demo video | [credits](docs/media/README.md) |
| Barlow font | console, demo video | OFL ([licence](visionflow/web/console/BARLOW-LICENSE.txt)) |

Research-only and non-commercial items are used for evaluation, not distributed
as bundled production assets. Before a commercial pilot or distribution, verify
rights for the specific models, datasets, footage and derived artifacts; replace
restricted or unclear materials or obtain separate permission.

The Zenodo 18195750 record is published as CC BY 4.0, but its author took the two
clips from a broadcaster's YouTube channel and from the AI City Challenge 2022.
Whether that licence covers the pictures themselves is unclear, so the demo video
does not use them. `demo.sh` still downloads one for local use.
