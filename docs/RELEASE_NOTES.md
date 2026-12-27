# VisionFlow 0.2.0 — public engineering preview

This release candidate matches the project package version, 0.2.0. It is
intended for local evaluation and controlled, non-safety-critical pilot discovery.

## Highlights

- Shared detection, tracking and event engine for recorded footage and live RTSP.
- Supervised camera processes, operator console, configurable lines and regions,
  rules, alert delivery, event evidence and retention.
- Structured object/event search, optional CLIP description search and trends.
- Per-camera accuracy calibration using independently marked samples.
- CPU-only Docker demo with generated credentials and localhost-only ports.
- Reproducible recorded-video workspace and documented frozen evaluations.

## Measured evidence

On the RTX 4050 development laptop, the final three simulated dual-RTSP runs
processed 100% of two 720p/25 FPS streams with 106–124 ms p95 event commit
latency and no saved events lost. These are short runs, not production capacity
or absolute delivery-latency guarantees. Earlier load-related failures remain
documented. The primary vehicle setup met the frozen count accuracy gate on
one of two unseen clips.

Read the full [platform evaluation](../qualification/PLATFORM-EVAL.md) before
choosing a pilot workflow.

## Getting started

See the [README](../README.md) for the one-command Docker demo,
the [platform guide](../PLATFORM.md) for camera configuration, and the
[pilot evaluation checklist](PILOT.md).

## Known limitations

Physical-camera and customer-site performance, long-duration operation and
larger fleets remain unqualified. Some alert rules failed frozen evaluations;
motorcycle overcounting, dense-scene occupancy errors and imperfect semantic
search are unresolved. The software does not perform face recognition, number
plate recognition or cross-camera identity tracking.

## Licensing and support

VisionFlow is rights reserved. See the [project notice](../LICENSE),
[third-party terms](../THIRD_PARTY.md) and [security policy](../SECURITY.md).
