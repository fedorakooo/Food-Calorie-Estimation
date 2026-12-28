from dataclasses import replace

import pytest

from food_calorie_estimation.vision.embeddings import BackboneSpec
from food_calorie_estimation.vision.fingerprints import crop_fingerprint, detector_fingerprint, image_fingerprint


def test_cache_identity_tracks_only_effective_preprocessing_inputs() -> None:
    spec = BackboneSpec("test", "abc", 224, 0.1)
    margin = replace(spec, crop_margin=0.2)
    digest = "a" * 64
    box = (0.0, 0.0, 1.0, 1.0)
    assert crop_fingerprint(digest, box, spec) != crop_fingerprint(digest, box, margin)
    assert image_fingerprint(digest, spec) == image_fingerprint(digest, margin)
    assert image_fingerprint(digest, spec) != image_fingerprint(digest, replace(spec, revision="def"))
    assert detector_fingerprint(digest, spec, 224) != image_fingerprint(digest, spec)
    assert detector_fingerprint(digest, spec, 224) == detector_fingerprint(digest, replace(margin, input_size=448), 224)
    assert detector_fingerprint(digest, spec, 224) != detector_fingerprint(digest, spec, 448)
    with pytest.raises(ValueError):
        crop_fingerprint(digest, (0, 0, float("nan"), 1), spec)
    with pytest.raises(ValueError, match="MLC001"):
        image_fingerprint("bad", spec)
