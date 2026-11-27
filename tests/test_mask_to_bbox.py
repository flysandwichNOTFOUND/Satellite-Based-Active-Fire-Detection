import numpy as np

from firedetect.data.mask_to_bbox import mask_to_boxes, to_yolo_lines
from firedetect.evaluate import match, prf1


def test_two_components():
    m = np.zeros((10, 10), dtype=np.uint8)
    m[1:3, 1:3] = 1
    m[6:9, 5:8] = 1
    assert sorted(mask_to_boxes(m)) == [(1, 1, 3, 3), (5, 6, 8, 9)]


def test_yolo_line():
    assert to_yolo_lines([(0, 0, 5, 5)], 10, 10) == ["0 0.250000 0.250000 0.500000 0.500000"]


def test_perfect_match():
    tp, fp, fn = match([((0, 0, 5, 5), 0.9)], [(0, 0, 5, 5)])
    assert (tp, fp, fn) == (1, 0, 0)
    assert prf1(tp, fp, fn) == (1.0, 1.0, 1.0)
