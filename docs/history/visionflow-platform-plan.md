# VisionFlow video analytics platform: accepted plan · 2026-12-26

Status: **accepted by the owner on 2026-12-26**. It replaces the work order in
[visionflow-phase2-direction.md](visionflow-phase2-direction.md). Milestones 1 to
4 are built, with open gates in the
[execution report](2026-12-26-visionflow-platform.md).

Full plan (private doc): https://claude.ai/artifact/TcWB6Uzh3YTTg8mvoGwegQ

Goal: a self-hosted platform that turns fixed cameras into counts, alerts and
searchable history, with video evidence behind each event and a measured
accuracy report per camera.

Milestones, in order, each gated by its test:
1. One engine for live and recorded video, plus vehicle accuracy on labelled clips.
2. Live cameras in the app: setup, supervision, live view, sign-in, retention.
3. Rules, alerts and evidence clips.
4. Accuracy reports per camera.
5. Search and trends.
6. Showcase release.

Gaps found in the code at `c3824d8`:
- `StreamAnalytics` builds `BoxTracker` without `Config.anchor`, so the live path
  always uses the centre anchor and can differ from recorded runs.
- GPU runtimes are reachable only through `benchmark_backend`. `relink.py` and
  `reid.py` are used only by evaluation tools.
- Four-camera throughput (145–152 FPS) was measured with Tiny. MOT accuracy was
  measured with the larger model (46.6 FPS on one stream).

Owner decisions: order adopted; stop after milestone 4 and ask; the demo scene is
a site entrance with people and vehicles; add an optional companion console.
