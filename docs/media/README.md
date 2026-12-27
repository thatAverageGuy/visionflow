# Demo video

`visionflow-demo.mp4` (70 s, 1080p, no sound) and its short preview
`visionflow-demo.webp`.

## What is real

- Boxes, ids, trails and counts over the footage are drawn from the tracks and
  events the engine wrote for each clip (YOLOX 640). Nothing was corrected.
- The console scenes are screen recordings of the real service with two cameras.
  The cameras are the clips below, looped over RTSP, so totals include every loop.
  The page was enlarged and a pointer was drawn for legibility.
- Both cameras ran at 25 FPS on the RTX 4050 laptop, with 99.4% of frames
  processed since the start, including start-up.
- The clips and takes were chosen for the demo. This is not an accuracy test;
  see the [measured results](../../qualification/PLATFORM-EVAL.md).

## What it gets wrong on these clips

- Old town: four people pass the line and three are counted. Two walk side by side.
- Market Street: four crossings are recorded while only the truck crosses. Ids
  swap between it and the bus behind it.
- Riverside road: "visible now" for the signal area often reads 0 while part of
  the waiting car is in view. Its box ends at the edge of the picture, where the
  area also ends.

## Footage credits

| Scene | Clip | Author | Licence |
| --- | --- | --- | --- |
| Riverside road, Ottawa | [Temporary traffic signal at Colonel By Drive](https://commons.wikimedia.org/wiki/File:Temporary_traffic_signal_at_Colonel_By_Drive.webm) | 137a | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Old town, Ljubljana | [Pedestrian area – during delivery time](https://commons.wikimedia.org/wiki/File:Pedestrian_area_%E2%80%93_during_delivery_time.webm) | Sounds of Changes | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Market Street, San Francisco | [Street traffic](https://commons.wikimedia.org/wiki/File:Street_traffic.webm) | [YouTube Editor](https://www.youtube.com/user/Editor) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

Changes: trimmed, resized, resampled to 25 FPS, sound removed, and boxes, lines
and text added. The authors do not endorse VisionFlow.

## Make it again

Put the three clips in `local/demo-video/clips` as H.264 at 25 FPS without sound:
`ottawa.mp4`, `market.mp4` and `ljubljana.mp4` (from second 2) at 1280x720, the
same names ending in `-hd.mp4` at 1920x1080, and `ljubljana-live.mp4`, which is
23 s of `ljubljana.mp4` from second 9. Then, with a graphics card:

```sh
python -m tools.demo_analyze yolox.onnx
python -m tools.demo_live mediamtx yolox.onnx clip-folder &   # wait about 90 s
PLAYWRIGHT=node_modules/playwright node tools/demo_record.mjs
python -m tools.demo_render docs/media/visionflow-demo.mp4
```

## Social preview

[VisionFlow social-preview artwork](visionflow-social-preview.jpg) (1280 × 640)
is an original illustrative marketing graphic for repository and social sharing.
The drawn camera, vehicles and tracking boxes are conceptual illustrations,
not captured analytics output or benchmark evidence. The video above is the
actual product demonstration.
