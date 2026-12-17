import numpy as np

from tools.pie_detector_recall import Tiled, match_boxes
from visionflow.cache import Box


def test_labeled_box_recall_uses_one_to_one_iou_matching():
    expected = [(0,0,10,10),(2,0,12,10)]
    assert len(match_boxes(expected,[(1,0,11,10)])) == 1
    assert match_boxes(expected,[(0,0,10,10),(4,0,14,10)]) == {0,1}
    assert match_boxes(expected,[(9,9,19,19)]) == set()


def test_tiled_boxes_are_merged_in_source_coordinates():
    image = np.zeros((10,10,3),dtype=np.uint8)
    image[...,0] = np.arange(10)
    image[...,1] = np.arange(10)[:,None]

    class Detector:
        def detect(self, crop):
            x, y, _ = crop[0,0]
            return (Box(4.5-x,4.5-y,1,1,.9,0),)

    assert Tiled(Detector()).detect(image) == (Box(4.5,4.5,1,1,.9,0),)
