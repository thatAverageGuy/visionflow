# Real-video fixtures

The first 12 seconds of each clip were sampled at 5 FPS and resized to 480×270.
Audio was removed. Only the manifest and attribution are tracked in git.
No source video or model weight is redistributed with the project. The three
cameras are distinct. Labels were placed by reviewing frame contact sheets of
unmodified imagery with a gate overlay, before detector prediction. The
foreground object's visible bounding-box center determines crossing. The named
descriptions are for reviewer orientation and require no identity recognition.
Labels are from one reviewer and can be imprecise on partially occluded objects.

| Asset | Split | Credit and license |
| --- | --- | --- |
| delivery | development | Sounds of Changes, [Pedestrian area – during delivery time](https://commons.wikimedia.org/wiki/File:Pedestrian_area_%E2%80%93_during_delivery_time.webm), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| people | holdout | Amada44, [People waiting to cross the street](https://commons.wikimedia.org/wiki/File:People_waiting_to_cross_the_street.webm), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| street | holdout | YouTube Editor attribution per Commons, [Street traffic](https://commons.wikimedia.org/wiki/File:Street_traffic.webm), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

The model is the [OpenCV Zoo YOLOX int8 export](https://huggingface.co/opencv/object_detection_yolox/tree/78c368f74ce73ee28fc7a1be418a598c71b58b52),
distributed with an Apache-2.0 license in that repository. SORT and ByteTrack
are the implementations in [Roboflow trackers](https://github.com/roboflow/trackers)
2.1.0 (Apache-2.0); no tracker source was copied into this project.

The source has no MOT identity or full-box annotations. We therefore score
direction and event timing, and leave IDF1/HOTA undefined. The exploratory
threshold is a screen for the scope of these fixtures. Two holdout cameras
are insufficient for a customer acceptance guarantee. All results use the raw
exactly matched box cache, with MOG2 as the independent motion baseline.
