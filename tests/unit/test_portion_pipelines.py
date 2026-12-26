from pathlib import Path

import pytest
from PIL import Image

from food_calorie_estimation.data.ingest import read_annotation_objects
from food_calorie_estimation.vision.embeddings import square_crop


def test_annotation_objects_keep_boxes_and_separate_the_coin(tmp_path: Path) -> None:
    annotation = tmp_path / "apple001T(1).xml"
    annotation.write_text(
        "<annotation><filename>apple001T(1).JPG</filename>"
        "<object><name>apple</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>90</ymax></bndbox></object>"
        "<object><name>coin</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>31</xmax><ymax>30</ymax></bndbox></object>"
        "<object><name>pear</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>5</xmax><ymax>9</ymax></bndbox></object>"
        "</annotation>",
        encoding="utf-8",
    )

    foods, coins = read_annotation_objects(annotation)

    assert foods == [("apple", (10.0, 20.0, 110.0, 90.0)), ("pear", None)]
    assert coins == [(1.0, 2.0, 31.0, 30.0)]


def test_square_crop_preserves_aspect_and_rejects_degenerate_boxes() -> None:
    image = Image.new("RGB", (200, 100), color=(10, 20, 30))

    assert square_crop(image, (50.0, 20.0, 150.0, 60.0), 0.2, 28).size == (28, 28)
    assert square_crop(image, None, 0.2, 28).size == (28, 28)
    with pytest.raises(ValueError, match="degenerate"):
        square_crop(image, (10.0, 10.0, 10.0, 20.0), 0.1, 28)
