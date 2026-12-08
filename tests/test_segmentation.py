import cv2
import numpy as np
import pytest

import processing
from helpers import GREEN, ORANGE, RED, circle_area, foliage, fruit_on_foliage, fruit_on_white, load_sample


def coverage(mask):
    return cv2.countNonZero(mask) / mask.size


@pytest.mark.parametrize("fruit,color", [("tomate", RED), ("orange", ORANGE), ("mangue", ORANGE)])
def test_warm_fruit_on_white_is_isolated(fruit, color):
    img, center, radius = fruit_on_white(color)
    mask, method = processing.segment(img, fruit)

    assert method == "grabcut"
    assert mask[center[1], center[0]] == 255          # le centre du fruit est dans le masque
    assert mask[5, 5] == 0 and mask[-5, -5] == 0      # les coins (fond) n'y sont pas
    expected = circle_area(radius) / mask.size
    assert coverage(mask) == pytest.approx(expected, rel=0.2)


def test_green_fruit_on_white_is_isolated():
    img, center, radius = fruit_on_white(GREEN)
    mask, method = processing.segment(img, "tomate")

    assert method == "grabcut"
    assert mask[center[1], center[0]] == 255
    assert mask[5, 5] == 0
    assert coverage(mask) == pytest.approx(circle_area(radius) / mask.size, rel=0.2)


@pytest.mark.parametrize("fruit", ["tomate", "orange", "mangue"])
def test_ripe_fruit_among_foliage_is_separated_from_leaves(fruit):
    """Le cas visé par la segmentation : un fruit chaud entouré de feuilles vertes."""
    img, center, radius = fruit_on_foliage(ORANGE if fruit != "tomate" else RED)
    mask, method = processing.segment(img, fruit)

    assert method == "grabcut"
    assert mask[center[1], center[0]] == 255
    for corner in [(5, 5), (5, -5), (-5, 5), (-5, -5)]:
        assert mask[corner] == 0, "un coin (feuillage) ne doit pas être dans le masque"
    assert coverage(mask) == pytest.approx(circle_area(radius) / mask.size, rel=0.35)


def test_off_center_ripe_fruit_is_found():
    img, center, _ = fruit_on_foliage(ORANGE, center=(120, 290))
    mask, method = processing.segment(img, "orange")

    assert method == "grabcut"
    assert mask[center[1], center[0]] == 255
    assert mask[5, -5] == 0


def test_mask_format():
    img, _, _ = fruit_on_white(RED)
    mask = processing.remove_background(img, "tomate")

    assert mask.dtype == np.uint8
    assert mask.shape == img.shape[:2]
    assert set(np.unique(mask)) <= {0, 255}


def test_segmentation_is_deterministic():
    img, _, _ = fruit_on_foliage(ORANGE)
    first = processing.remove_background(img, "orange")
    second = processing.remove_background(img, "orange")
    assert np.array_equal(first, second)


def test_unknown_fruit_type_does_not_crash():
    img, _, _ = fruit_on_white(RED)
    mask = processing.remove_background(img, "banane")
    assert mask.shape == img.shape[:2]


def test_image_without_fruit_does_not_crash():
    plain = np.full((300, 300, 3), 128, np.uint8)
    mask, method = processing.segment(plain, "tomate")
    assert mask.shape == plain.shape[:2]
    assert method == "hsv"  # aucun germe fiable : méthode de secours


def test_small_image_is_supported():
    img, center, _ = fruit_on_white(RED, size=120, radius=40)
    mask = processing.remove_background(img, "tomate")
    assert mask.shape == img.shape[:2]
    assert mask[center[1], center[0]] == 255


def test_green_fruit_among_green_leaves_synthetic():
    """Fruit vert lisse entouré de feuillage vert texturé : le masque doit rester centré sur le fruit."""
    for seed in range(3):
        img = foliage(400, seed=seed)
        cv2.circle(img, (200, 200), 90, (90, 200, 100), -1)
        mask, method = processing.segment(img, "tomate")

        assert method == "grabcut-centre"
        assert mask[200, 200] == 255
        for corner in [(5, 5), (5, -5), (-5, 5), (-5, -5)]:
            assert mask[corner] == 0
        assert coverage(mask) == pytest.approx(circle_area(90) / mask.size, rel=0.4)


def test_texture_channel_distinguishes_smooth_fruit_from_veined_leaf():
    """Le 3e canal donné à GrabCut doit être élevé sur une zone texturée (feuille) et quasi nul sur une zone lisse (fruit)."""
    rng = np.random.RandomState(0)
    img = np.full((200, 200, 3), (60, 140, 70), np.uint8)
    noise = rng.uniform(0.6, 1.4, (200, 100, 1)).astype(np.float32)
    img[:, :100] = np.clip(np.array((60, 140, 70), np.float32) * noise, 0, 255).astype(np.uint8)  # moitié gauche : texturée

    features = processing._color_texture_image(img)
    textured, smooth = features[20:-20, 20:80, 2].mean(), features[20:-20, 120:180, 2].mean()

    assert features.shape == (200, 200, 3) and features.dtype == np.uint8
    assert textured > 10 * max(smooth, 1)


def test_dull_region_is_not_taken_for_a_green_fruit():
    """Un fond terne (gris) ne doit pas être pris pour un fruit par la segmentation à a priori central."""
    gray = np.full((300, 300, 3), 120, np.uint8)
    rng = np.random.RandomState(0)
    gray = np.clip(gray.astype(np.int16) + rng.randint(-15, 15, gray.shape), 0, 255).astype(np.uint8)
    assert processing._segment_center_prior(gray) is None


# --- Photos réelles (images d'exemple du dépôt) ---------------------------------------------

def test_green_tomatoes_among_leaves_real_photo():
    """Fruit vert dans le feuillage : le masque ne doit ni couvrir toute l'image ni prendre la grande feuille."""
    img = load_sample("tomato_green_01.jpg")
    height, width = img.shape[:2]
    mask, method = processing.segment(img, "tomate")

    assert method == "grabcut-centre"
    assert 0.05 <= coverage(mask) <= 0.50
    assert mask[int(0.497 * height), int(0.396 * width)] == 255      # centre de la grosse tomate
    assert mask[int(0.864 * height), int(0.167 * width)] == 0        # grande feuille en bas à gauche


def test_turning_tomato_real_photo_keeps_a_small_mask():
    img = load_sample("tomato_turning_01.jpg")
    mask, method = processing.segment(img, "tomate")
    assert method == "grabcut"
    assert 0.01 <= coverage(mask) <= 0.40
