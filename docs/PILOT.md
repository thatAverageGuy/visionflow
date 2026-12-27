# Evaluating VisionFlow at your site

VisionFlow is intended for controlled evaluation of fixed-camera video analytics.
A pilot should answer whether a specific camera, scene and rule meet an agreed
operational requirement. The existing benchmark is not a promise of site accuracy.

## Candidate pilot workflows

| Workflow | Start with | Validate before operational use |
| --- | --- | --- |
| Entrance counting | One gate and bidirectional people or vehicle counts | Misses, duplicate counts, peak traffic, occlusion |
| Vehicle flow | Fixed road or driveway camera | Per-direction/class accuracy, motorcycles, idle groups |
| Dwell monitoring | One defined area with a dwell threshold | Alert precision, recall, delay and quiet-period behavior |
| Event investigation | Time/class/camera filters and evidence clips | Evidence completeness, indexing and retrieval |
| Occupancy trends | Visible objects in a defined area | Compare with independent ground truth; do not equate visible objects with actual occupancy |

## Before starting

- Confirm authorization to process the camera footage and use the selected models.
- Provide a fixed camera or representative recordings, with resolution, frame rate,
  lighting conditions, typical crowd/traffic density and target crossing geometry.
- Choose the object classes, time window and one or two workflows to evaluate.
- Agree on the host, network access, retention, user roles and any alert destinations.
- Agree on success metrics before tuning. Use separate configuration and
  held-out evaluation footage, including difficult operating conditions.

## Evaluation sequence

1. Run locally with the proposed cameras and draw lines and zones.
2. Collect representative samples and label expected crossings or events
   independently of VisionFlow's output.
3. Tune only on configuration footage. Freeze the configuration and scoring rules.
4. Measure on held-out footage; report precision/recall, count error, duplicate
   events, false alerts per camera-hour and the sample size.
5. Measure sustained frame throughput, p95 event commit and alert delivery
   latency separately, reconnect behavior, evidence availability and disk use.
6. Review failures and explicitly decide whether to accept, restrict or reject each
   workflow. Keep manual oversight during the pilot.

## Known boundaries

The public evaluation uses simulated RTSP cameras. Physical-site performance,
long-duration reliability and multi-site capacity remain unverified. Some rule
types fail frozen tests; dense traffic and motorcycle identity switches are known
weak points. Semantic search produces ranking suggestions rather than verified
matches. Do not use the platform as a sole safety, security or emergency system.

See the [benchmark report](../qualification/PLATFORM-EVAL.md),
[platform guide](../PLATFORM.md) and [third-party usage notes](../THIRD_PARTY.md).

## Project enquiries

For non-confidential evaluation questions, use the
[repository issues](https://github.com/thatAverageGuy/visionflow/issues).
For private deployment discussions, contact the
[maintainer](https://github.com/thatAverageGuy) through an available contact
channel. Do not upload private footage, camera URLs, credentials, identifiable
customer material or site security details to GitHub.
