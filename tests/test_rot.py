import cv2
import numpy as np
import pytest

import processing
from helpers import RED, add_dark_spots, fruit_on_white, load_sample


def masks_with_rot_fraction(percent, size=100):
    """Masque de fruit plein + masque de pourriture couvrant `percent` % du fruit."""
    fruit = np.full((size, size), 255, np.uint8)
    rot = np.zeros((size, size), np.uint8)
    n_pixels = int(round(size * size * percent / 100))
    rot.flat[:n_pixels] = 255
    return rot, fruit


def test_threshold_constant_matches_documentation():
    assert processing.ROT_THRESHOLD_PERCENT == 2.0


@pytest.mark.parametrize("percent,expected_category", [(0, 0), (1, 0), (1.9, 0), (2, 3), (5, 3), (40, 3)])
def test_severity_threshold(percent, expected_category):
    rot, fruit = masks_with_rot_fraction(percent)
    result = processing.analyze_rot_severity(rot, fruit)
    assert result["category"] == expected_category


def test_severity_labels_and_colors():
    healthy = processing.analyze_rot_severity(*masks_with_rot_fraction(0))
    rotten = processing.analyze_rot_severity(*masks_with_rot_fraction(20))
    assert healthy["level"].startswith("Sain") and healthy["color"] == "#4CAF50"
    assert rotten["level"].startswith("Fortement atteint") and rotten["color"] == "#F44336"
    assert rotten["percentage"] == 20
    assert healthy["description"] and rotten["description"]


def test_severity_without_rot_mask():
    result = processing.analyze_rot_severity(None, np.full((10, 10), 255, np.uint8))
    assert result["level"] == "Aucune pourriture"
    assert result["percentage"] == 0


def test_severity_with_empty_fruit_mask():
    empty = np.zeros((10, 10), np.uint8)
    result = processing.analyze_rot_severity(empty, empty)
    assert result["level"] == "Erreur"


def test_clean_fruit_is_healthy():
    img, _, _ = fruit_on_white(RED)
    mask = processing.remove_background(img, "tomate")
    rot = processing.detect_rot(img, mask)
    assert processing.analyze_rot_severity(rot, mask)["category"] == 0


def test_spotted_fruit_is_detected_as_rotten():
    img, center, radius = fruit_on_white(RED)
    spotted = add_dark_spots(img, center, radius)
    mask = processing.remove_background(spotted, "tomate")
    rot = processing.detect_rot(spotted, mask)
    result = processing.analyze_rot_severity(rot, mask)
    assert result["category"] == 3
    assert result["percentage"] >= 2


def test_rot_is_only_searched_inside_the_fruit():
    """Des taches sombres dans le fond (hors fruit) ne doivent pas être comptées."""
    img, center, radius = fruit_on_white(RED)
    cv2.circle(img, (30, 30), 20, (70, 70, 70), -1)  # tache dans le coin, hors du fruit
    mask = processing.remove_background(img, "tomate")
    rot = processing.detect_rot(img, mask)
    assert rot[30, 30] == 0


def test_rot_mask_has_image_shape():
    img, _, _ = fruit_on_white(RED)
    mask = processing.remove_background(img, "tomate")
    rot = processing.detect_rot(img, mask)
    assert rot.shape == mask.shape


@pytest.mark.parametrize("name", ["tomato_green_01.jpg", "tomato_turning_01.jpg", "tomato_turning_02.jpg"])
def test_healthy_real_tomatoes_are_not_flagged(name):
    img = load_sample(name)
    mask = processing.remove_background(img, "tomate")
    rot = processing.detect_rot(img, mask)
    assert processing.analyze_rot_severity(rot, mask)["category"] == 0
