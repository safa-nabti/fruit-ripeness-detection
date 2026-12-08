"""Garde-fous sur le jeu d'images d'exemple et la mesure de précision (evaluation/evaluate.py)."""
import os

from evaluation import evaluate
from helpers import SAMPLES

VALID = {
    "fruit": {"tomate", "orange", "mangue"},
    "maturity": {"", "immature", "maturation", "mure"},
    "rot": {"sain", "abime"},
}


def test_labels_are_valid_and_files_exist():
    for row in evaluate.load_labels():
        assert os.path.exists(os.path.join(SAMPLES, row["file"])), f"image manquante : {row['file']}"
        for column, allowed in VALID.items():
            assert row[column] in allowed, f"{row['file']} : valeur invalide pour « {column} » : {row[column]!r}"


def test_every_sample_has_a_label():
    labeled = {row["file"] for row in evaluate.load_labels()}
    images = {f for f in os.listdir(SAMPLES) if f.lower().endswith((".jpg", ".jpeg", ".png"))}
    assert images == labeled, f"images sans étiquette ou étiquettes sans image : {images ^ labeled}"


def test_wilson_interval():
    low, high = evaluate.wilson_interval(9, 9)
    assert 65 < low < 75 and high == 100
    low, high = evaluate.wilson_interval(0, 0)
    assert (low, high) == (0.0, 0.0)
    low, high = evaluate.wilson_interval(5, 10)
    assert low < 50 < high


def test_accuracy_on_sample_images_does_not_regress():
    """Garde-fou : la précision sur les images d'exemple ne doit pas s'effondrer (seuils un peu sous les valeurs mesurées)."""
    maturity_ok, maturity_total, rot_ok, rot_total, _ = evaluate.evaluate()
    assert maturity_ok >= 5 and maturity_ok / maturity_total >= 0.7
    assert rot_ok >= 8 and rot_ok / rot_total >= 0.85


def test_new_segmentation_beats_the_hsv_baseline_on_maturity():
    new_ok, total, _, _, _ = evaluate.evaluate()
    base_ok, _, _, _, _ = evaluate.evaluate(baseline=True)
    assert new_ok > base_ok
