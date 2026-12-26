# VisionFlow platform

VisionFlow turns fixed cameras into counts and alerts that can be checked.
Every crossing or alert links to a short video clip, and each camera can get an
accuracy report measured on its own footage. It runs on one machine and sends
nothing anywhere unless an alert destination is added.

## Try it

With Docker and curl installed:

```sh
./demo.sh            # a public traffic clip as a live camera, with the console
./demo.sh --verify   # score the count on that clip against its labels
./demo.sh --search   # also search by description (600 MB more)
./demo.sh --stop     # stop and delete the demo's data
```

It downloads the clip (Zenodo 18195750, CC BY 4.0) and YOLOX-Tiny (Apache-2.0),
checks their hashes, and prints the console address and a new password. It runs
on the processor at 10 frames per second. `--verify` last gave 19 of 23 labelled
crossings found, with 19 of 20 counts real.

## Start

Python 3.13 and FFmpeg with `libx264` are needed.

```sh
uv venv .venv
uv pip sync requirements.txt
uv pip install --no-deps -e ".[live,console]"
.venv/bin/visionflow serve --camera-host 192.168.1.20 --weights yolox.onnx
.venv/bin/visionflow console      # optional, in a second terminal
```

The service answers on http://127.0.0.1:8000 and the console on
http://127.0.0.1:8100. In the console, add a camera by its RTSP address, draw a
line or area on its picture, and choose **Save and turn on**.

| Option of `serve` | Purpose |
| --- | --- |
| `--camera-host HOST` | An address cameras may be read from. Without one, no camera can be added. |
| `--alert-host HOST` | An address alerts may be sent to. |
| `--weights FILE` | YOLOX model. Without it, cameras count anything that moves. |
| `--runtime auto` | Uses the graphics card if ONNX Runtime supports it, otherwise the processor. The runtime in use is shown under Health. |
| `--reid FILE` | Person matching weights for "keep identities when people are briefly hidden". |
| `--listen 0.0.0.0` | Reach the service from other machines. Refused until a sign-in exists. |

`visionflow user NAME` creates an administrator, and `--role viewer` a
read-only user; `--remove` deletes one. Once any user exists, everyone must sign in. There is no TLS:
put a TLS proxy in front before crossing an untrusted network.

## Parts

```mermaid
flowchart LR
    Cam["RTSP cameras"] --> P1["One process per camera"]
    P1 --> E["Shared engine: detect, track, count"]
    Rec["Recorded video"] --> E
    E --> L["SQLite ledger"]
    E --> C["Evidence clips"]
    L --> A["Service API"]
    C --> A
    A --> D["Webhook or MQTT"]
    A --> K["Optional console"]
    S["Supervisor"] --> P1
```

- **One engine.** Live and recorded video use the same code, and a test
  requires identical events from both.
- **One process per camera.** The supervisor restarts a crashed or silent
  process, waiting longer after repeated failures. One bad stream cannot stop
  another.
- **Saved before shown.** A crossing is committed to disk before it is reported.
  Event cursors never repeat, even after old events are deleted.
- **The console is optional.** It is a separate process that uses only the
  public API. Removing it changes nothing in the service.

Live view is an annotated still picture refreshed about four times a second.
The plan suggested a streaming gateway. This is simpler, needs no extra
service, and shows exactly what the engine saw. It is not smooth video.

## Alert rules

| Rule | Fires when |
| --- | --- |
| Restricted area | an object is seen inside the area twice |
| Staying too long | one object stays inside for the set time |
| Stopped object | one object stays in the area and barely moves for the set time |
| Wrong way | an object crosses a line in the chosen direction |
| Too many inside | more objects than the limit are inside for the set time |

"Staying too long" and "too many inside" passed the frozen test on labelled
footage. The other three did not, so the console adds them paused. See the
[results](qualification/PLATFORM-EVAL.md#alert-rules-on-labelled-footage).

Rules can follow a weekly schedule in local time, including overnight. After an
alert, a rule stays quiet for its set time, and held-back alerts are counted.
A webhook with a key carries an HMAC-SHA256 signature. Delivery retries for a
day, so receivers should ignore a repeated `alert_id`.

## Accuracy reports

1. Record a sample from the camera.
2. Mark every crossing on the plain video. VisionFlow's own count stays hidden.
3. The report shows crossings found and counts that were real, each with its
   likely range, and links to every miss and extra.

Fewer than 20 marked crossings cannot support a verdict. The report says
whether a person or an AI did the marking.

## Search and trends

The console's **Search** page lists the objects each camera saw, filtered by
camera, class, line or area, and time, with a picture and the evidence clip. A
camera's **Trends** tab shows objects by hour of day and where they stood.

Search by description needs a folder with the ONNX export of CLIP ViT-B/32
(MIT), given as `serve --search-model DIR`, and `pip install -e ".[search]"`.
It ranks pictures and is often wrong; see the measured table.

## Privacy and retention

Video stays on the machine. Events and alerts are kept 90 days and clips 14 by
default, set per camera. Object pictures follow the clip period, and object
records follow the event period. Camera addresses, including their passwords, are in
`platform.sqlite3`, which only its owner can read. They are never returned by
the API or written to logs. Back up the workspace folder with the service
stopped, and protect that copy too.

## Limits

- Without a model, motion counting has no idea what moved. An object already on
  the line when the camera starts can split later objects into two.
- "Visible now" is what the camera sees, not a count of everyone inside. In
  dense traffic it reads far too low.
- Dense crowds, faces, number plates and following people between cameras are
  not supported.
- MQTT was tested against a stand-in broker, not a real one.
- The cameras tested so far were simulated from video files over RTSP.

Measured results are in
[qualification/PLATFORM-EVAL.md](qualification/PLATFORM-EVAL.md).
