"""Mesure la précision de FruitInsight sur les images de `samples/`.

Compare les prédictions de `processing.py` aux étiquettes manuelles de `labels.csv`,
puis affiche un tableau et la précision. Aucune interface graphique n'est nécessaire.

Usage (depuis la racine du projet) :
    python evaluation/evaluate.py             # méthode actuelle
    python evaluation/evaluate.py --baseline  # ancienne segmentation HSV seule, pour comparer

Pour mesurer sur davantage d'images : les placer dans `samples/` et ajouter une ligne par image
dans `labels.csv` (colonnes : file, fruit, maturity, rot).
  - fruit    : tomate, orange ou mangue
  - maturity : immature, maturation ou mure (laisser vide si non évaluée, ex. fruit abîmé)
  - rot      : sain ou abime
"""
import csv
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import processing  # noqa: E402

LEVEL_TO_LABEL = {
    "Mûre": "mure",
    "En Maturation": "maturation",
    "Immature (Verte)": "immature",
}


def wilson_interval(successes, total, z=1.96):
    """Intervalle de confiance à 95 % (méthode de Wilson) d'une proportion, en pourcentage."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return 100 * max(0.0, center - margin), 100 * min(1.0, center + margin)


def load_labels():
    with open(os.path.join(ROOT, "evaluation", "labels.csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(baseline=False, verbose=True):
    """Retourne (maturité_ok, maturité_total, pourriture_ok, pourriture_total, lignes)."""
    rows = load_labels()
    maturity_ok = maturity_total = rot_ok = rot_total = 0
    lines = []

    for row in rows:
        image = cv2.imread(os.path.join(ROOT, "samples", row["file"]))
        if image is None:
            raise FileNotFoundError(f"image introuvable : samples/{row['file']}")

        if baseline:
            mask, method = processing._segment_hsv(image, row["fruit"]), "hsv"
        else:
            mask, method = processing.segment(image, row["fruit"])
        coverage = 100 * cv2.countNonZero(mask) / mask.size  # part de l'image retenue comme « fruit »

        pred_mat = LEVEL_TO_LABEL.get(processing.detect_maturity(image, mask, row["fruit"])["level"], "?")
        mat_ok = None
        if row["maturity"]:
            mat_ok = pred_mat == row["maturity"]
            maturity_total += 1
            maturity_ok += mat_ok

        rot_mask = processing.detect_rot(image, mask)
        severity = processing.analyze_rot_severity(rot_mask, mask)
        pred_rot = "abime" if severity["category"] >= 1 else "sain"
        r_ok = pred_rot == row["rot"]
        rot_total += 1
        rot_ok += r_ok

        lines.append(dict(file=row["file"], fruit=row["fruit"], coverage=coverage, method=method,
                          maturity_true=row["maturity"], maturity_pred=pred_mat, maturity_ok=mat_ok,
                          rot_true=row["rot"], rot_pred=pred_rot, rot_percent=severity["percentage"], rot_ok=r_ok))
    return maturity_ok, maturity_total, rot_ok, rot_total, lines


def main():
    baseline = "--baseline" in sys.argv
    maturity_ok, maturity_total, rot_ok, rot_total, lines = evaluate(baseline)

    print("Segmentation :", "HSV seule (baseline)" if baseline else "méthode actuelle")
    header = f"{'Image':<24}{'Fruit':<8}{'Masque':<8}{'Méthode':<16}{'Maturité (réel → prédit)':<34}{'Pourriture (réel → prédit)'}"
    print(header)
    print("-" * (len(header) + 6))
    for r in lines:
        mat = "n/a" if r["maturity_ok"] is None else \
            f"{r['maturity_true']} → {r['maturity_pred']} {'OK' if r['maturity_ok'] else 'ERREUR'}"
        rot = f"{r['rot_true']} → {r['rot_pred']} ({r['rot_percent']}%) {'OK' if r['rot_ok'] else 'ERREUR'}"
        print(f"{r['file']:<24}{r['fruit']:<8}{r['coverage']:>4.0f} %  {r['method']:<16}{mat:<34}{rot}")
    print("-" * (len(header) + 6))
    print(f"Images : {len(lines)}")
    for name, ok, total in (("Maturité  ", maturity_ok, maturity_total), ("Pourriture", rot_ok, rot_total)):
        low, high = wilson_interval(ok, total)
        print(f"{name} : {ok}/{total} corrects ({100 * ok / max(total, 1):.0f} %), intervalle de confiance à 95 % : {low:.0f}-{high:.0f} %")


if __name__ == "__main__":
    main()
