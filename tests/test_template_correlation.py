import cv2
import numpy as np
import pytest

from mktracker.detection.template_correlation import TemplateCorrelator


@pytest.mark.parametrize("shape", [(147, 141), (189, 336), (96, 192)])
def test_shared_transforms_match_opencv_normalized_coefficients(shape):
    random = np.random.default_rng(25)
    image = random.integers(0, 256, shape, dtype=np.uint8)
    templates = [random.integers(0, 256, size, dtype=np.uint8)
                 for size in [(32, 31), (41, 63), (61, 51)]]
    matcher = TemplateCorrelator(templates)
    for frame in (image, np.zeros_like(image), image):
        for actual, template in zip(matcher.scores(frame), templates):
            expected = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
            np.testing.assert_allclose(actual, expected, atol=4e-6)


def test_shared_mask_energy_matches_original_cosine_scores():
    random = np.random.default_rng(26)
    image = random.random((146, 141), dtype=np.float32)
    mask = random.integers(0, 2, (130, 125)).astype(np.float32)
    templates = [random.integers(0, 2, mask.shape).astype(np.float32) * mask for _ in range(3)]
    matcher = TemplateCorrelator(templates, mask=mask)
    energy = np.maximum(cv2.matchTemplate(image * image, mask, cv2.TM_CCORR), 0)
    for actual, template in zip(matcher.scores(image), templates):
        numerator = cv2.matchTemplate(image, template, cv2.TM_CCORR)
        expected = numerator / np.sqrt(energy * (template * template).sum())
        np.testing.assert_allclose(actual, expected, atol=4e-6)


def test_templates_larger_than_the_search_region_cannot_match():
    matcher = TemplateCorrelator([np.ones((40, 60), np.float32)])
    assert next(matcher.scores(np.zeros((20, 30), np.uint8))).max() == 0


def test_single_main_outline_score_matches_opencv():
    from mktracker.detection.item_geometry import ItemHudLocator, ItemGeometry

    random = np.random.default_rng(27)
    frame = random.integers(0, 256, (540, 960, 3), dtype=np.uint8)
    locator = ItemHudLocator()
    geometry = ItemGeometry(90, 35, 1., .5)
    patch = cv2.warpAffine(frame, np.float32([[1, 0, -215], [0, 1, -40]]), (215, 210))
    edges = cv2.Canny(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 40, 100)
    expected = max(float(cv2.matchTemplate(edges, template, cv2.TM_CCORR_NORMED,
                                           mask=locator.main_mask)[0, 0])
                   for template in locator.main_templates)
    assert locator._main_support(frame, geometry) == pytest.approx(expected, abs=1e-6)
