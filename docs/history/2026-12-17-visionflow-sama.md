# VisionFlow · Sama public dataset checkpoint

VisionFlow remains the active priority. Local engineering commit `d10f198`
adds a reproducible CC BY 4.0 Sama Drives California screening lane. The
local pull contains 42 original 848×480 viewer images from seven recordings,
the associated dataset annotations, and 203 mapped vehicle boxes. Thirty-six
frames are daylight and six are cloudy night frames from one recording.
The seven exposed recordings are development groups. Preserve recording
prefixes in future splits. [Publisher dataset card](https://huggingface.co/datasets/SamaAI/sama-drives-california)

| Conditions | Boxes | Original INT8 YOLOX matches | YOLOX Tiny ORT matches |
| --- | ---: | ---: | ---: |
| All | 203 | 109 | 85 |
| Day | 181 | 104 | 84 |
| Night | 22 | 5 | 1 |

Both models used score threshold 0.25 and same-class one-to-one IoU 0.5.
Median detector time was 1,215.10 versus 192.57 ms. Tiny was 6.31× faster
and dropped labeled-box recall from 53.7% to 41.9%. The one night recording
was weak for both. The guard completed the paired run in 60.07 seconds,
sampled peak tree RSS at 280,048 KiB, and exited cleanly. All 70 tests passed.
These are correlated development frames from moving cameras. The measured
outcome is labeled-box recall, distinct from AP or fixed-gate counting.

Local evidence is in `~/Desktop/visionflow/local/production-corpus/sama`.
The SHA-256 of `comparison.json` is
`d9a85332ab7cfda402e29419de77fe713d0614b2d9c6412a58d6d8824e613bc7`.
The verified `inputs.sha256` manifest hashes to
`da79a0b3a5da3fdf75b1a799bdfee2d82f277431de2eda76daf3f824d13cbb82`.
Acquisition and benchmark commands are in the engineering checkout's
`qualification/SAMA.md`. All imagery, label files and raw traces stayed local.

Also probed the already downloaded Montreal, Tokyo and Ottawa source WebMs.
All three are 1920×1080. Montreal is approximately 29.97 FPS over 19.95 s,
Tokyo 25 FPS over 58.56 s, and Ottawa approximately 59.94 average FPS
over 20.02 s. Native timing probes are retained locally. Proceed next with
native-timestamp Montreal and Tokyo gate labeling and a darker vehicle
development subset for error isolation. Fixed-camera human review,
untouched test coverage and the sustained live qualification remain open.
