import numpy as np
import pytest

import processing
from helpers import GREEN, ORANGE, RED, fruit_on_white, load_sample


def data(h=0, s=0, v=0, r=0, g=0, b=0):
    return {"h_mean": h, "s_mean": s, "v_mean": v, "r_mean": r, "g_mean": g, "b_mean": b}


# --- Règles de décision (valeurs moyennes imposées) -------------------------------------------

@pytest.mark.parametrize("r,g,expected", [
    (200, 50, "Mûre"),               # rouge dominant
    (50, 200, "Immature (Verte)"),   # vert dominant
    (120, 115, "En Maturation"),     # valeurs proches
])
def test_tomato_rules(r, g, expected):
    assert processing.detect_tomato_maturity(data(r=r, g=g))["level"] == expected


@pytest.mark.parametrize("h,s,r,g,expected", [
    (12, 200, 230, 140, "Mûre"),               # orange vif
    (30, 150, 200, 190, "En Maturation"),      # jaune-vert / orange pâle
    (42, 150, 90, 150, "Immature (Verte)"),    # vert dominant : doit gagner sur « en maturation » (h entre 40 et 45)
    (60, 150, 80, 150, "Immature (Verte)"),
])
def test_orange_rules(h, s, r, g, expected):
    assert processing.detect_orange_maturity(data(h=h, s=s, r=r, g=g))["level"] == expected


@pytest.mark.parametrize("h,s,r,g,expected", [
    (60, 150, 80, 150, "Immature (Verte)"),
    (20, 150, 220, 150, "Mûre"),
    (40, 120, 170, 170, "En Maturation"),
])
def test_mango_rules(h, s, r, g, expected):
    assert processing.detect_mango_maturity(data(h=h, s=s, r=r, g=g))["level"] == expected


@pytest.mark.parametrize("func,args", [
    (processing.detect_tomato_maturity, dict(r=200, g=50)),
    (processing.detect_orange_maturity, dict(h=12, s=200, r=230, g=140)),
    (processing.detect_mango_maturity, dict(h=20, s=150, r=220, g=150)),
])
def test_result_structure(func, args):
    result = func(data(**args))
    assert set(result) >= {"level", "percentage", "color", "description"}
    assert 0 <= result["percentage"] <= 100
    assert result["color"].startswith("#")


# --- detect_maturity (de l'image au verdict) ---------------------------------------------------

def test_empty_mask_gives_error():
    img, _, _ = fruit_on_white(RED)
    empty = np.zeros(img.shape[:2], np.uint8)
    assert processing.detect_maturity(img, empty, "tomate")["level"] == "Erreur"


def test_unknown_fruit_type():
    img, _, _ = fruit_on_white(RED)
    mask = processing.remove_background(img, "tomate")
    assert processing.detect_maturity(img, mask, "banane")["level"] == "Type inconnu"


def test_red_tomato_is_ripe():
    img, _, _ = fruit_on_white(RED)
    mask = processing.remove_background(img, "tomate")
    assert processing.detect_maturity(img, mask, "tomate")["level"] == "Mûre"


def test_green_tomato_is_immature():
    img, _, _ = fruit_on_white(GREEN)
    mask = processing.remove_background(img, "tomate")
    assert processing.detect_maturity(img, mask, "tomate")["level"] == "Immature (Verte)"


def test_orange_orange_is_ripe():
    img, _, _ = fruit_on_white(ORANGE)
    mask = processing.remove_background(img, "orange")
    assert processing.detect_maturity(img, mask, "orange")["level"] == "Mûre"


def test_green_mango_is_immature():
    img, _, _ = fruit_on_white(GREEN)
    mask = processing.remove_background(img, "mangue")
    assert processing.detect_maturity(img, mask, "mangue")["level"] == "Immature (Verte)"


def test_green_tomato_real_photo_is_immature():
    """Photo réelle d'une tomate verte au milieu des feuilles."""
    img = load_sample("tomato_green_01.jpg")
    mask = processing.remove_background(img, "tomate")
    assert processing.detect_maturity(img, mask, "tomate")["level"] == "Immature (Verte)"
