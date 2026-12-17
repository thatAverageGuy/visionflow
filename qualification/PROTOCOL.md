# Production qualification protocol v1

Targets are declared in [the machine-readable protocol](protocol.json).
They apply to fixed-camera vehicle and pedestrian counting first. Zone
presence, completed dwell, and occupancy require independent time-series
or visit ground truth. Industrial counting requires site-specific classes
and cadence. The release artifacts and all previously inspected footage
belong to development for this round, including both earlier holdouts.

## Corpus and scoring

Use camera or scene group as the split key across all derivatives, even
when recordings have different resolutions or adjacent time windows.
Register author, license, URL, release, source hash and native time base
before scoring. Freeze gates and independently review crossing timestamps
against source video. A second reviewer checks a stratified 20% sample.
Record ambiguity and exclusions before prediction. Licensed preexisting
identity or box labels are a separate research lane. Trajectory-derived
and pseudo-label outputs cannot qualify the human-labeled event gate.
Report scores per camera, condition, class, gate and direction. Normalize
directional count error as sum of absolute per-camera/gate/direction/class
count errors divided by total truth crossings. Keep false events in
unlabeled directions in the numerator. Bootstrap by camera.

MOTChallenge and DanceTrack are candidates for pedestrian and occlusion
comparisons. BDD100K is a road/moving-camera candidate under its restricted
data license. UA-DETRAC and VisDrone remain pending release-specific
license verification. AI City 2021 movement counting remains pending
license and annotation access review. None of these candidates is admitted
by this protocol. The commercial qualification lane uses rights-verified
media with independent review.

## CPU experiment rules

Use the development i5-13420H, one OpenCV thread, CPU 8, one guarded
window at a time. GPU providers are excluded. Keep the existing quiet,
thermal and throttle gates and 120-second ceiling. Check guard containment
before running detached workers. Start each repetition in a new process.
Rotate case order each repetition, separate first frame and cold startup,
and use matching frames, sinks, thresholds and model artifacts for paired
runtime comparisons. Log raw nanosecond samples, measured processor time,
wall time, sampled process-tree RSS and environment. Report decoded,
effective, detector and replay rates separately. Measure decode,
preprocessing, inference, postprocessing, tracking, counting, rendering,
encoding writes and artifact finalization. Report queue/DB visibility where
the workspace is exercised. Experimental backends stay opt-in.

Use MOG2/centroid and full-rate YOLOX/SORT and ByteTrack as baselines.
Screen runtime, model size and precision first. Keep preprocessing and
decoding shared when changing runtime. Compare tracker variants on exactly
the same scored boxes. Use development for diagnostic and quantization
choices, validation for selection, and untouched test for one final run.
Plot the validation Pareto frontier before selection. A candidate only moves
forward if it satisfies the declared promotion rule and accuracy gates.
Native code, further processes or batching require profile evidence.

## Deployment boundaries

Recorded, CPU edge, live single, multi-camera and GPU are distinct claims.
Keep processing local until authentication, source allowlisting, TLS,
retention, and operator privacy have been qualified. GPU experiments require
explicit hardware clearance. Sustained soak requires a separately cleared
monitored host budget. Use controlled short faults for development now.

See [the production engineering study](PRODUCTION.md) for the measured
configuration frontiers, the deployment profile dispositions and
reproduction commands.
