# AI event review (substitute for the two-person review) · 2026-12-18

The owner said there is no human reviewer and told Claude to do the review.
These labels are **AI-reviewed, not independent human review**. They do not
satisfy the frozen entrance requirements in [PRODUCTION.md](PRODUCTION.md) and
[REVIEW.md](REVIEW.md). Those require 400 reviewed events, 120 locked test
events and two independent people. Nothing here is "human-qualified".

## How the review was done

- **Reviewer.** Claude (the same agent that built and tuned the pipeline).
- **Material.** The source file `local/production-corpus/ottawa.webm`
  (SHA-256 `9fcef2db…`), checked against the packet hash. The gate was drawn
  from the ledger endpoints (64, 518.4)–(851.2, 518.4).
- **Method.**
  - Contact sheets at 4 frames per second over the whole 20 s, to find every
    vehicle that reached the gate.
  - For each candidate, a native-cadence strip (every third frame, 0.05 s)
    to place the moment the bottom-centre of the visible box reached the line.
  - Model output was not displayed during labelling. It was compared only
    after `qualification/labels/ottawa-ai-review.csv` was written.
- **Not blind.** Earlier in the same session the reviewer had seen that the
  model produced 7 Ottawa events, and roughly when. A human second reviewer
  would not have that exposure. Treat the agreement below as an upper bound.

## Ottawa result (20 s, gate `approach`, cars, SUVs, buses, trucks)

The AI review found 7 crossings, all `negative_to_positive` (moving down the
image), all fully visible, one vehicle each. A red SUV approaching at the very
end has not reached the gate by the last frame (20.003 s), so it is not an event.

| Label (bottom-centre, s) | Model crossing time (box centre, s) | Offset |
| ---: | ---: | ---: |
| 2.33 | 2.585 | +0.25 |
| 4.81 | 5.264 | +0.45 |
| 8.06 | 8.406 | +0.35 |
| 11.40 | 11.880 | +0.48 |
| 13.27 | 13.506 | +0.24 |
| 16.40 | 16.952 | +0.55 |
| 18.43 | 19.105 | +0.68 |

- **Count and direction:** 7 of 7, with no false and no missed events
  (precision 1.0, recall 1.0).
- **Timing:** the model is always later, by a median of 0.45 s. That is the
  anchor convention, not a detection error. The counter crosses with the box
  centre, while reviewers place the bottom-centre. At each label time, the
  model's own box bottom was already 7–41 px past the gate and its centre
  was still 60–140 px above it (checked in `tracks.jsonl`). Four of the seven
  offsets exceed the 0.5 s matching tolerance in the protocol. A bottom-centre
  anchor for vehicles would align the two conventions. That change is
  recommended before any timing-sensitive use.
- **Camera:** the view zooms and pans slowly during the clip, with no hard
  cuts (ffmpeg `scdet` maximum score 3.2). Gates are fixed in pixels, so a
  moving view shifts the gate on the road. Counts still matched because all
  traffic used one lane.

## Tokyo: reviewed for suitability, rejected

A review crop around `scramble-center` showed a dissolve at about 20 s and a
new viewpoint by 21 s. Scene detection found hard cuts at 12.5, 30.7, 36.2,
39.1, 45.8, 49.4, 52.0 and 54.4 s. The Tokyo source is an **edited montage of
several camera positions**, not a fixed camera. A pixel-fixed gate covers a
different patch of the crossing in each shot, so per-event labels against it
have no meaning. No Tokyo events were labelled. The earlier Tokyo chatter
numbers in [CAPABILITIES.md](CAPABILITIES.md) are confounded by these cuts, as
well as by crowd density.

## What this does and does not qualify

- **Does:** development-grade evidence that, on one sparse fixed-lane traffic
  clip, the counter's per-vehicle count and direction agree with careful
  frame-level review, and that the timing offset is explained by the anchor.
- **Does not:**
  - a production accuracy claim;
  - any test-split result (Ottawa was previously exposed and tuned on);
  - any pedestrian or crowd claim;
  - anything a client should rely on without labels on their own cameras.
- **Still needed:** the review volume and independence in PRODUCTION.md.
  If no human is ever available, the honest product claim is "AI-reviewed on
  public development clips" plus a client-side acceptance test on the client's
  own footage.

## Follow-up: bottom-centre anchor (`config.anchor = "bottom"`)

There is a new config option, `anchor` (`center` is the default and keeps
earlier behaviour; `bottom` uses the box bottom-centre). Ottawa was rerun
headless with each anchor (ledger `0e2904d7c328ceff…`).

| Anchor | Events | Direction correct | Offset vs AI labels |
| --- | ---: | ---: | --- |
| center | 7 | 7 | +0.24 to +0.68 s (4 of 7 outside 0.5 s) |
| bottom | 7 | 7 | −0.03 to −0.14 s (all within 0.15 s) |

Recommendation: use `anchor: "bottom"` for vehicle gates, where the ground
contact point is visible. Keep `center` where lower bodies are often hidden,
such as crowds. This was measured on the same exposed clip as the labels.

## Search for more reviewable footage

Every other local or freely licensed clip checked so far has camera motion.
Montreal is a telephoto pan along a queue. The Chicago Jane Byrne Interchange
and Lake Shore Drive clips on Wikimedia Commons (CC BY-SA 4.0, SHA-1 values
match Commons) are drone shots with continuous drift. A fixed-pixel gate cannot
be labelled on any of them. More AI review needs fixed-camera footage, which
the owner will source.
