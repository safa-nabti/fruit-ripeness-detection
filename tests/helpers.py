"""Images synthétiques et utilitaires partagés par les tests."""
import os

import cv2
import numpy as np

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")

# Couleurs BGR
RED = (40, 40, 210)
ORANGE = (20, 130, 250)
GREEN = (60, 170, 60)
GRAY = (70, 70, 70)


def fruit_on_white(color, size=400, radius=130, center=None):
    """Un disque de couleur sur fond blanc."""
    img = np.full((size, size, 3), 255, np.uint8)
    center = center or (size // 2, size // 2)
    cv2.circle(img, center, radius, color, -1)
    return img, center, radius


def foliage(size=400, seed=0):
    """Fond de « feuillage » : verts sombres bruités + feuilles elliptiques (reproductible)."""
    rng = np.random.RandomState(seed)
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (35, 90, 40)
    for _ in range(60):
        center = (int(rng.randint(0, size)), int(rng.randint(0, size)))
        axes = (int(rng.randint(15, 45)), int(rng.randint(6, 18)))
        shade = int(rng.randint(50, 130))
        cv2.ellipse(img, center, axes, int(rng.randint(0, 180)), 0, 360, (shade // 3, shade, shade // 3), -1)
    noise = rng.randint(-12, 12, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def fruit_on_foliage(color, size=400, radius=95, center=None):
    img = foliage(size)
    center = center or (size // 2, size // 2)
    cv2.circle(img, center, radius, color, -1)
    # léger relief pour ne pas avoir un aplat parfait
    highlight = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(highlight, (center[0] - radius // 3, center[1] - radius // 3), radius // 3, 255, -1)
    img[highlight > 0] = np.clip(img[highlight > 0].astype(np.int16) + 25, 0, 255).astype(np.uint8)
    return img, center, radius


def add_dark_spots(img, center, radius, count=6, spot_radius=14, seed=1):
    """Ajoute des taches grises (zones « pourries ») à l'intérieur du fruit."""
    rng = np.random.RandomState(seed)
    out = img.copy()
    for _ in range(count):
        angle = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0, radius * 0.6)
        pos = (int(center[0] + dist * np.cos(angle)), int(center[1] + dist * np.sin(angle)))
        cv2.circle(out, pos, spot_radius, GRAY, -1)
    return out


def circle_area(radius):
    return np.pi * radius ** 2


def load_sample(name):
    img = cv2.imread(os.path.join(SAMPLES, name))
    assert img is not None, f"image d'exemple introuvable : {name}"
    return img
