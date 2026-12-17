import numpy as np

from visionflow.relink import Relinker


def frame(colour_box):
    image = np.full((200, 300, 3), 128, np.uint8)
    for (x1, y1, x2, y2), colour in colour_box:
        image[y1:y2, x1:x2] = colour
    return image


def test_lost_track_is_relinked_by_appearance_and_position():
    r = Relinker(max_gap=60)
    red, blue = (0, 0, 220), (220, 0, 0)
    for f in range(10):
        r.update(f, frame([((50+f, 50, 90+f, 130), red)]), ((1, (50+f, 50, 90+f, 130), .9, 0),))
    # Hidden for 20 frames, then the tracker issues a new id nearby.
    rows = r.update(30, frame([((70, 50, 110, 130), red)]), ((7, (70, 50, 110, 130), .9, 0),))
    assert rows[0][0] == 1 and r.relinks == 1
    rows = r.update(31, frame([((71, 50, 111, 130), red)]), ((7, (71, 50, 111, 130), .9, 0),))
    assert rows[0][0] == 1


def test_different_appearance_or_class_is_not_relinked():
    r = Relinker(max_gap=60)
    red, blue = (0, 0, 220), (220, 0, 0)
    for f in range(10):
        r.update(f, frame([((50, 50, 90, 130), red)]), ((1, (50, 50, 90, 130), .9, 0),))
    rows = r.update(30, frame([((55, 50, 95, 130), blue)]), ((7, (55, 50, 95, 130), .9, 0),))
    assert rows[0][0] == 7
    rows = r.update(31, frame([((55, 50, 95, 130), red)]), ((8, (55, 50, 95, 130), .9, 2),))
    assert rows[0][0] == 8 and r.relinks == 0


def test_original_id_returning_undoes_a_conflicting_relink():
    r = Relinker(max_gap=60)
    red = (0, 0, 220)
    for f in range(10):
        r.update(f, frame([((50, 50, 90, 130), red)]), ((1, (50, 50, 90, 130), .9, 0),))
    r.update(20, frame([((60, 50, 100, 130), red)]), ((7, (60, 50, 100, 130), .9, 0),))
    rows = r.update(21, frame([((60, 50, 100, 130), red), ((150, 50, 190, 130), red)]),
                    ((7, (60, 50, 100, 130), .9, 0), (1, (150, 50, 190, 130), .9, 0)))
    assert sorted(row[0] for row in rows) == [1, 7]
