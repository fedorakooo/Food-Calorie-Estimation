import numpy as np
import pytest
from PIL import Image

from food_calorie_estimation.pipelines.train_detector import build_targets, detection_summary, match_detections
from food_calorie_estimation.vision.detector import box_iou, decode_boxes, letterbox, non_maximum_suppression


def test_box_helpers_overlap_suppress_and_letterbox() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], dtype=float)

    assert box_iou(boxes[:1], boxes)[0] == pytest.approx([1.0, 81 / 119, 0.0])
    assert non_maximum_suppression(boxes, np.array([0.6, 0.9, 0.5]), 0.5).tolist() == [1, 2]
    canvas = letterbox(Image.new("RGB", (200, 100), (255, 0, 0)), 56)
    assert canvas.size == (56, 56)
    assert canvas.getpixel((10, 10)) == (255, 0, 0) and canvas.getpixel((10, 40)) != (255, 0, 0)


def test_targets_mark_cells_near_the_centre_and_decode_back_to_the_box() -> None:
    boxes = np.array([[0.25, 0.25, 0.75, 0.5], [0.05, 0.8, 0.07, 0.82]])
    classes, targets, positive = build_targets(boxes, np.array([0, 1]), grid=16)

    assert classes[0].sum() == 16 and classes[1].sum() == 1  # 4 x 4 centre cells; a tiny box keeps one cell
    assert positive.sum() == 17 and bool(classes[1, 12, 0])
    centres = (np.arange(16) + 0.5) / 16
    distances = np.stack(
        [
            centres[None, :] - targets[0],
            centres[:, None] - targets[1],
            targets[2] - centres[None, :],
            targets[3] - centres[:, None],
        ]
    )
    decoded = decode_boxes(np.log(np.maximum(distances * 16, 1e-6)))
    assert np.allclose(decoded[:, 6, 8], boxes[0], atol=1e-5)


def test_matching_is_one_to_one_and_average_precision_counts_hits() -> None:
    truth = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
    detections = np.array([[0, 0, 10, 9], [1, 0, 10, 10], [50, 50, 60, 60]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])

    matched = match_detections(detections, scores, truth)
    summary = detection_summary(scores, matched >= 0, n_truth=2)

    assert matched.tolist() == [0, -1, -1]  # the duplicate of an already matched object is a false positive
    assert summary["average_precision"] == pytest.approx(0.5)
    assert summary["recall"] == pytest.approx(0.5) and summary["precision"] == pytest.approx(1.0)
