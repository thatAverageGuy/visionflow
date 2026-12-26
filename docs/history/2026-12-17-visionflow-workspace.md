# VisionFlow Workspace 0.1.0 · 2026-12-17

The implementation is locally committed at `7e3a2bc` on `codex/workspace`
in `~/Desktop/visionflow`. The recorded-video toolkit now has a persistent
operator workspace, a versioned HTTP API, an installable Python package,
a headless workflow, and a non-root container. The earlier engineering
fixtures and evaluation remain available.

## Delivered workflow

- Upload, validate, deduplicate, and fingerprint video and detector caches.
  Draw multiple direction gates in source coordinates, configure methods,
  and queue repeatable jobs.
- Track durable job state in SQLite. Idempotent requests, bounded admission,
  isolated processing, cancellation, retry lineage, restart recovery, and
  transactional event indexing cover the local single-worker workflow.
- Stream validated box caches, events, timing records, and annotated H.264
  output. Save source/model hashes, config, stage profiles and artifact
  hashes in each run manifest.
- Inspect synchronized annotated video, direction totals and event stages.
  Add revisioned review decisions, export the review snapshot, and compare
  completed runs on one source and gate configuration. Assess exported
  events against independent JSONL labels with a separate CLI command.
- Use the underlying Python processing library with a supplied detector and
  streaming sinks, or use the packaged headless `visionflow analyze` command.

## Verification

50 tests passed. The suite covers job admission and idempotency, cancellation,
retry, recovery, source validation, streaming caches, independent event
scoring, artifact visibility and hashes, review revisions, run comparison and
headless export. Starlette emitted one deprecation warning from its test client.

An isolated Chromium test used the wheel installed outside the repository.
It completed sample setup, job submission, annotated playback, event review
and a narrow viewport check. The same installed wheel produced a two-event
headless export. The final `visionflow-workspace:local` image ran as UID
10001, generated a sample run, served H.264 byte ranges, and preserved both
event records after restarting on the same volume. Image ID
`sha256:e6bfd047e5e7ed9096bee66fe097c52ca3178333fd57c50f492f98f0daf15d2a`.

## Paired application evidence

Three local API jobs replayed the same 60 decoded frames and detector cache
from the independently labeled [Ljubljana vehicle fixture](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm).
The packaged assessment matched against the two existing labels within
0.6 s. The case is a product-path replay of previously evaluated data.

| SORT configuration | Detection frames used | TP | FP | FN | F1 | Core replay fps | Worker wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Class separated | 60 | 2 | 3 | 0 | 0.571 | 376.4 | 0.737 s |
| Grouped vehicles | 60 | 2 | 0 | 0 | 1.000 | 419.3 | 0.711 s |
| Grouped vehicles, every second frame | 30 | 0 | 0 | 2 | 0.000 | 766.8 | 0.648 s |

The sampling configuration default remains one detection per frame. The
cached replay metric covers decode, detection replay, tracking and counting.
Worker wall time additionally covers output and summarization.

A separate application job loaded the real int8 YOLOX weights, processed
all 28 frames of the [Cologne night fixture](https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm),
and exported the expected crossing at frame 14. It measured 0.64 core FPS
during functional verification with other local activity. No comparative
speed claim is made from that run. The guarded paired and real inference
runs peaked at 46°C and 59°C respectively, with throttle count 1 unchanged
and GPU suspended. A one-frame backend probe found equivalent output shape
and maximum difference of about 2.4e-7 for the OpenCV and ONNX Runtime
int8 paths. That probe did not justify adding an ONNX Runtime dependency.

## Evidence and scope

See `WORKSPACE.md` in the local repo for installation, container launch,
API and reproduction. The wheel and operator screenshots are private
artifacts under `local/product-0.1.0-dist` and `local/product-final-screens`.
The local evidence index `workspace-release-evidence.sha256` SHA-256 is
`5a5f021c779b9c7b5a90cce5b7fa8fe276a9dbd880d5190e8aed6662a85bb2ff`.
No code, media, model weights, or wheel was published.

The release scope is recorded video, local single-operator review and a
single worker. Broader pilot accuracy, live feeds and shared deployment
remain separate qualification work. The existing vehicle study used three
crossings across two held-out camera excerpts.
