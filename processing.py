"""Traitement d'image de FruitInsight.

Ce module ne dépend ni de PyQt5 ni de matplotlib : il peut donc être utilisé
(et testé) sans interface graphique. Il contient :

- la segmentation du fruit (suppression du fond et des feuilles) : germe de couleur HSV + GrabCut ;
- l'estimation de la maturité (tomate, orange, mangue) ;
- la détection et la sévérité de la pourriture.

Toutes les images sont au format BGR (convention OpenCV).
"""
import cv2
import numpy as np

FRUITS = ("tomate", "orange", "mangue")

# Seuil (en % de la surface du fruit) au-delà duquel le fruit est jugé pourri
ROT_THRESHOLD_PERCENT = 2.0


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def _segment_hsv(image, fruit_type):
    """
    Segmentation HSV simple (méthode de secours, voir `remove_background`).
    - Segmentation HSV multi-seuils avec plages de teinte par fruit
    - Gère les fruits mûrs ET immatures (verts)
    - Filtre les contours par taille et circularité pour écarter les feuilles

    Retourne un masque binaire (255 = fruit, 0 = fond).
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    if fruit_type == "tomate":
        # Tomate : vert (immature, 35-90), orange/rose (maturation, 10-35), rouge (mûre, 0-10 ou 170-180)
        sat_threshold = 40  # Seuil relevé pour rejeter les feuilles mates
        val_min, val_max = 30, 250
        fruit_hue_ranges = [(0, 10), (170, 180), (45, 85)]  # Vert franc uniquement (45-85), pas le vert pâle des feuilles

    elif fruit_type == "orange":
        # Orange : vert (immature, 35-90), jaune (maturation, 20-40), orange (mûre, 5-20)
        sat_threshold = 40  # Seuil de saturation
        val_min, val_max = 35, 250
        fruit_hue_ranges = [(5, 85)]  # Plage 5-85 : exclut le vert pâle des feuilles (100+)

    elif fruit_type == "mangue":
        # Mangue : vert (immature, 40-90), jaune/orange (maturation, 15-40), rouge/orange (mûre, 0-20)
        sat_threshold = 35  # Seuil plus bas pour les couleurs variées de la mangue
        val_min, val_max = 30, 255
        fruit_hue_ranges = [(0, 25), (15, 90)]  # Rouge/orange (mûre) + jaune + vert (immature)

    else:  # valeurs par défaut
        sat_threshold = 40
        val_min, val_max = 35, 250
        fruit_hue_ranges = [(5, 85)]

    # Création des masques
    sat_mask = cv2.inRange(s, sat_threshold, 255)
    val_mask = cv2.inRange(v, val_min, val_max)

    # Masque des plages de teinte du fruit
    fruit_hue_mask = np.zeros_like(h)
    for h_min, h_max in fruit_hue_ranges:
        fruit_hue_mask |= cv2.inRange(h, h_min, h_max)

    # Combinaison des masques teinte, saturation et valeur
    combined_mask = cv2.bitwise_and(fruit_hue_mask, sat_mask)
    combined_mask = cv2.bitwise_and(combined_mask, val_mask)

    # Opérations morphologiques
    kernel_size = 11 if fruit_type == "mangue" else 13
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Recherche des contours et filtrage par taille/circularité
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Le contour doit être assez grand pour être un fruit (pas une feuille)
        valid_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)

            # Circularité : 4*pi*aire / périmètre² (cercle = 1.0, formes allongées < 1.0)
            if perimeter > 0:
                circularity = (4 * np.pi * area) / (perimeter ** 2)
            else:
                circularity = 0

            # Un fruit est généralement grand (>1000 px) et assez circulaire
            # Les feuilles sont plus petites ou très allongées
            min_circularity = 0.28 if fruit_type == "mangue" else 0.35
            if area > 1000 and circularity > min_circularity:
                valid_contours.append(cnt)

        if valid_contours:
            # On garde le plus grand contour valide (le fruit principal)
            largest_contour = max(valid_contours, key=cv2.contourArea)
            fruit_mask = np.zeros_like(combined_mask)
            cv2.drawContours(fruit_mask, [largest_contour], -1, 255, -1)
            fruit_mask = cv2.GaussianBlur(fruit_mask, (5, 5), 0)
            _, fruit_mask = cv2.threshold(fruit_mask, 127, 255, cv2.THRESH_BINARY)
            return fruit_mask

    # Aucun fruit valide trouvé : on retourne le masque combiné
    return combined_mask


# --- Segmentation principale : germe de couleur + GrabCut --------------------
WORK_SIDE = 480  # taille (px) du plus grand côté pour le calcul (rapide, résultat remis à l'échelle)

# Couleurs « chaudes » (fruit mûr ou en maturation) : plages de teinte OpenCV (0-180), S et V minimales
WARM = {
    "tomate": dict(hues=[(0, 25), (165, 180)], s_min=50, v_min=50),
    "orange": dict(hues=[(5, 38)], s_min=90, v_min=60),
    "mangue": dict(hues=[(0, 38), (165, 180)], s_min=60, v_min=60),
}
# Couleur verte (fruit immature)
GREEN = dict(hues=[(33, 90)], s_min=60, v_min=40)


def _color_mask(hsv, spec):
    h, s, v = cv2.split(hsv)
    mask = np.zeros(h.shape, np.uint8)
    for h_min, h_max in spec["hues"]:
        mask |= cv2.inRange(h, h_min, h_max)
    mask = cv2.bitwise_and(mask, cv2.inRange(s, spec["s_min"], 255))
    return cv2.bitwise_and(mask, cv2.inRange(v, spec["v_min"], 255))


def _best_blob(mask, min_area):
    """
    Meilleure composante connexe : grande ET compacte (un fruit est convexe,
    un amas de feuilles ne l'est pas).
    Retourne (masque de la composante, aire en pixels, solidité) ou None.
    """
    k = max(3, int(min(mask.shape) * 0.03) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_score = None, 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = area / hull_area if hull_area > 0 else 0.0
        score = area * solidity ** 2
        if score > best_score:
            best, best_score = (cnt, area, solidity), score
    if best is None:
        return None
    cnt, area, solidity = best
    blob = np.zeros_like(mask)
    cv2.drawContours(blob, [cnt], -1, 255, -1)
    return blob, area, solidity


def _choose_seed(warm, green, total_area):
    """
    Choisit le germe de segmentation : couleur chaude (fruit mûr) ou verte (fruit immature).
    Les feuilles étant vertes, la couleur chaude est prioritaire quand elle est fiable.
    Retourne le masque germe, ou None si aucune séparation fiable n'est possible.
    """
    warm_ok = False
    if warm is not None:
        _, area, solidity = warm
        frac = area / total_area
        warm_ok = (frac >= 0.05 and solidity >= 0.70) or (frac >= 0.02 and solidity >= 0.88)

    green_ok = False
    if green is not None:
        _, area, solidity = green
        frac = area / total_area
        green_ok = solidity >= 0.85 and frac <= 0.85  # >85 % : le fruit et le feuillage sont confondus

    if green_ok and warm_ok:
        # Un grand blob vert compact bat un petit blob chaud (ex. : reflet jaune sur un fruit vert)
        if green[1] / total_area >= 0.25 and warm[1] / total_area < 0.10:
            return green[0]
        return warm[0]
    if warm_ok:
        return warm[0]
    if green_ok:
        return green[0]
    return None


CENTER_SIDE = 320      # taille de travail (px) de la segmentation à a priori central
CENTER_VOTE = 0.75     # part minimale des essais GrabCut qui doivent classer un pixel « fruit »
TEXTURE_WINDOW = 7     # fenêtre (px, à CENTER_SIDE) de calcul de la texture locale
TEXTURE_GAIN = 8       # amplification de la texture pour l'utiliser comme canal d'image


def _color_texture_image(small):
    """
    Image à 3 canaux donnée à GrabCut : couleur (canaux a et b de Lab) + texture locale.

    Un fruit vert et une feuille ont presque la même teinte, mais le fruit est lisse alors que la feuille
    est parcourue de nervures et de bords. L'écart-type local de la luminosité sert de troisième canal :
    GrabCut peut ainsi séparer deux zones de même couleur par leur texture.
    """
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    window = max(5, int(round(max(small.shape[:2]) * TEXTURE_WINDOW / CENTER_SIDE)) | 1)
    mean = cv2.blur(gray, (window, window))
    mean_sq = cv2.blur(gray * gray, (window, window))
    texture = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    texture = np.clip(texture * TEXTURE_GAIN, 0, 255).astype(np.uint8)
    return cv2.merge([lab[..., 1], lab[..., 2], texture])


def _grabcut_center_once(features, core):
    """Un essai GrabCut avec a priori central ; retourne un masque 0/1 (float32)."""
    height, width = features.shape[:2]
    gc_mask = np.full((height, width), cv2.GC_BGD, np.uint8)
    gc_mask[int(height * 0.10):int(height * 0.90), int(width * 0.10):int(width * 0.90)] = cv2.GC_PR_FGD
    lo, hi = core
    gc_mask[int(height * lo):int(height * hi), int(width * lo):int(width * hi)] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(features, gc_mask, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                5, cv2.GC_INIT_WITH_MASK)
    return ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.float32)


def _largest_blob(mask):
    """Garde la plus grande composante connexe d'un masque binaire (ou retourne None)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    blob = np.zeros_like(mask)
    cv2.drawContours(blob, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return blob


def _segment_center_prior(image):
    """
    Segmentation de secours pour les fruits verts cachés dans le feuillage.

    La couleur ne suffit pas (fruit et feuilles sont verts) : on utilise donc deux indices.
    1. La **texture** : le fruit est lisse, la feuille a des nervures (voir `_color_texture_image`).
    2. Un **a priori central** : comme dans la plupart des photos de fruits, le fruit occupe le centre.
       GrabCut reçoit le centre comme « fruit sûr », une zone élargie comme « fruit probable » et les
       bords comme « fond sûr ». Il est lancé 2 fois (deux tailles de zone centrale) et seuls les pixels
       retenus par les deux essais sont gardés.

    Le masque est ensuite nettoyé par une ouverture morphologique proportionnelle à la taille du fruit
    (rayon du plus grand cercle inscrit) : un fruit est épais et arrondi, alors que pédoncules,
    tiges et lambeaux de feuilles sont fins et disparaissent.

    La séparation reste approximative (le fruit et les feuilles ont des couleurs voisines).
    Retourne un masque à la taille de `image`, ou None si le résultat n'est pas plausible.
    """
    height, width = image.shape[:2]
    scale = CENTER_SIDE / max(height, width)
    small = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
    features = _color_texture_image(small)

    votes = np.zeros(small.shape[:2], np.float32)
    cores = ((0.30, 0.70), (0.38, 0.62))
    try:
        for core in cores:
            votes += _grabcut_center_once(features, core)
    except cv2.error:
        return None
    mask = ((votes / len(cores)) >= CENTER_VOTE).astype(np.uint8) * 255

    k = max(3, int(min(mask.shape) * 0.03) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = _largest_blob(mask)
    if mask is None:
        return None
    # Ouverture adaptative : retire les structures plus fines que ~45 % du rayon du fruit
    radius = cv2.distanceTransform(mask, cv2.DIST_L2, 5).max()
    k = max(3, int(2 * 0.45 * radius) | 1)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = _largest_blob(opened)
    if mask is None:
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = cv2.contourArea(contours[0])
    hull_area = cv2.contourArea(cv2.convexHull(contours[0]))
    fraction = area / float(mask.size)
    solidity = area / hull_area if hull_area > 0 else 0.0
    # Plausible = ni minuscule, ni toute l'image, et de forme assez compacte
    if not (0.03 <= fraction <= 0.75 and solidity >= 0.60):
        return None
    result = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    _, result = cv2.threshold(result, 127, 255, cv2.THRESH_BINARY)

    # Un fruit est coloré : une région terne (gris, blanc, noir) n'est pas un fruit vert
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
    if np.median(saturation[result > 0]) < 50:
        return None
    return result


def remove_background(image, fruit_type):
    """Isole le fruit et retourne son masque binaire (255 = fruit). Voir `segment`."""
    return segment(image, fruit_type)[0]


def segment(image, fruit_type):
    """
    Isole le fruit (suppression du fond et des feuilles).

    1. Un « germe » est déterminé par la couleur (HSV) : le plus grand blob compact
       de couleur chaude (fruit mûr), sinon de couleur verte (fruit immature).
    2. L'algorithme GrabCut affine ce germe pour épouser le contour réel du fruit.
    3. Si aucun germe de couleur fiable n'existe (fruit vert caché dans le feuillage), GrabCut est
       lancé avec un a priori central et une information de texture (`_segment_center_prior`) ;
       en dernier recours, la segmentation HSV simple `_segment_hsv` est utilisée.

    Retourne (masque binaire, méthode utilisée) : "grabcut", "grabcut-centre" ou "hsv" (dernier recours).
    """
    height, width = image.shape[:2]
    scale = WORK_SIDE / max(height, width)
    if scale < 1:
        small = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = image
    small_h, small_w = small.shape[:2]
    total_area = float(small_h * small_w)

    hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
    min_area = 0.01 * total_area
    warm = _best_blob(_color_mask(hsv, WARM.get(fruit_type, WARM["orange"])), min_area)
    green = _best_blob(_color_mask(hsv, GREEN), min_area)

    seed = _choose_seed(warm, green, total_area)
    if seed is None:
        # Pas de germe de couleur fiable (fruit vert dans le feuillage) : GrabCut avec a priori central
        centered = _segment_center_prior(image)
        if centered is not None:
            return centered, "grabcut-centre"
        return _segment_hsv(image, fruit_type), "hsv"

    # Initialisation de GrabCut : cœur du germe = fruit sûr, couronne = incertain, loin = fond sûr
    gc_mask = np.full((small_h, small_w), cv2.GC_BGD, np.uint8)
    k = max(3, int(min(small_h, small_w) * 0.08))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    core = cv2.erode(seed, kernel)
    gc_mask[cv2.dilate(seed, kernel) > 0] = cv2.GC_PR_BGD
    gc_mask[seed > 0] = cv2.GC_PR_FGD
    gc_mask[core > 0] = cv2.GC_FGD
    if cv2.countNonZero(core) == 0:
        gc_mask[seed > 0] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)  # résultat reproductible
    try:
        cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
        refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        refined = seed

    # Garde-fou : un résultat très éloigné du germe est jugé incohérent
    seed_area = cv2.countNonZero(seed)
    refined_area = cv2.countNonZero(refined)
    if refined_area < 0.4 * seed_area or refined_area > 2.5 * seed_area:
        refined = seed

    # Plus grande composante, trous remplis, retour à la taille d'origine
    contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    final_small = np.zeros_like(refined)
    cv2.drawContours(final_small, [largest], -1, 255, -1)
    final = cv2.resize(final_small, (width, height), interpolation=cv2.INTER_LINEAR)
    _, final = cv2.threshold(final, 127, 255, cv2.THRESH_BINARY)
    return final, "grabcut"



# ---------------------------------------------------------------------------
# Pourriture
# ---------------------------------------------------------------------------
def detect_rot(image, fruit_mask):
    """
    Détecte les zones de pourriture en limitant les faux positifs (feuilles, branches)
    - Analyse uniquement les pixels À L'INTÉRIEUR du masque du fruit
    - Seuils de saturation/valeur stricts
    - Seuil Laplacien élevé pour ignorer la texture des tiges
    - Bordure du fruit exclue (le contour fruit/fond crée un gradient qui n'est pas de la pourriture)

    Retourne un masque binaire des zones pourries.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Le contour du fruit crée un fort gradient (fruit/fond) qui n'est pas de la pourriture :
    # on analyse seulement l'intérieur du masque, en retirant une fine bordure.
    border = max(3, int(min(image.shape[:2]) * 0.012))
    fruit_mask = cv2.erode(fruit_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border, border)))

    # Masque pour les zones de pourriture: faible saturation + basse luminosité
    # MAIS à l'intérieur du fruit uniquement
    low_saturation = cv2.inRange(s, 0, 45)  # Faible saturation
    low_value = cv2.inRange(v, 0, 130)  # Zones sombres uniquement

    gray_brown_mask = cv2.bitwise_and(low_saturation, low_value)
    gray_brown_mask = cv2.bitwise_and(gray_brown_mask, fruit_mask)

    # REJETTE les zones vertes (feuilles résiduelles)
    green_mask = cv2.inRange(h, 25, 105)  # Plage de vert élargie
    gray_brown_mask = cv2.bitwise_and(gray_brown_mask, cv2.bitwise_not(green_mask))

    # Morphologie pour nettoyer
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    gray_brown_mask = cv2.morphologyEx(gray_brown_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    gray_brown_mask = cv2.morphologyEx(gray_brown_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Détection de zones molles (gradient élevé) - SEULEMENT dans le fruit
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
    laplacian_normalized = np.uint8(np.clip(np.abs(laplacian), 0, 255))

    texture_mask = cv2.inRange(laplacian_normalized, 60, 255)
    texture_mask = cv2.bitwise_and(texture_mask, fruit_mask)
    texture_mask = cv2.bitwise_and(texture_mask, cv2.bitwise_not(green_mask))

    # Combiner les deux masques
    return cv2.bitwise_or(gray_brown_mask, texture_mask)


def analyze_rot_severity(rot_mask, fruit_mask):
    """Évalue la sévérité de la pourriture (pourcentage de la surface du fruit)."""
    if rot_mask is None:
        return {
            "level": "Aucune pourriture",
            "percentage": 0,
            "color": "#4CAF50",
            "description": "Le fruit semble sain",
        }

    fruit_area = cv2.countNonZero(fruit_mask)
    rot_area = cv2.countNonZero(rot_mask)

    if fruit_area == 0:
        return {
            "level": "Erreur",
            "percentage": 0,
            "color": "#888888",
            "description": "Impossible d'analyser le fruit",
        }

    rot_percentage = (rot_area / fruit_area) * 100

    # Évaluation de la sévérité
    if rot_percentage < ROT_THRESHOLD_PERCENT:
        severity = "Sain (traces mineures)"
        color = "#4CAF50"
        description = "Surface propre, sans défaut apparent"
        category = 0
    else:
        severity = "Fortement atteint (à jeter)"
        color = "#F44336"
        description = "Présence de zones sombres ou de décomposition"
        category = 3

    return {
        "level": severity,
        "percentage": int(rot_percentage),
        "color": color,
        "description": description,
        "category": category,
    }


# ---------------------------------------------------------------------------
# Maturité
# ---------------------------------------------------------------------------
def detect_maturity(image, fruit_mask, fruit_type):
    """
    Calcule la maturité en utilisant uniquement les pixels du fruit.
    Retourne un dictionnaire : level, percentage, color, description.
    """
    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    fruit_pixels_hsv = image_hsv[fruit_mask > 0]
    fruit_pixels_bgr = image[fruit_mask > 0]

    if len(fruit_pixels_hsv) == 0:
        return {"level": "Erreur", "percentage": 0, "color": "#888888",
                "description": "Impossible de détecter le fruit"}

    # Valeurs moyennes sur les pixels du fruit (1er moment de chaque histogramme).
    # Choix de conception : la médiane et le pic de l'histogramme ont été testés à la place de la moyenne,
    # sans amélioration (5/7 au lieu de 6/7 sur samples/) : voir « Rôle des histogrammes » dans le README.
    data = {
        "h_mean": np.mean(fruit_pixels_hsv[:, 0]),
        "s_mean": np.mean(fruit_pixels_hsv[:, 1]),
        "v_mean": np.mean(fruit_pixels_hsv[:, 2]),
        "b_mean": np.mean(fruit_pixels_bgr[:, 0]),
        "g_mean": np.mean(fruit_pixels_bgr[:, 1]),
        "r_mean": np.mean(fruit_pixels_bgr[:, 2]),
    }

    if fruit_type == "tomate":
        return detect_tomato_maturity(data)
    elif fruit_type == "orange":
        return detect_orange_maturity(data)
    elif fruit_type == "mangue":
        return detect_mango_maturity(data)
    return {"level": "Type inconnu", "percentage": 0, "color": "#888888",
            "description": "Type de fruit non pris en charge"}


def detect_tomato_maturity(data):
    r = data['r_mean']
    g = data['g_mean']

    red_green_ratio = r / max(g, 1)
    green_red_ratio = g / max(r, 1)

    # Tomate ROUGE : le rouge doit être nettement plus élevé que le vert
    # Tomate VERTE : le vert doit être nettement plus élevé que le rouge

    # MÛRE - Rouge dominant (R > G et R/G > 1.15)
    if r > g and red_green_ratio > 1.15:
        return {
            "level": "Mûre",
            "percentage": 90,
            "color": "#F44336",
            "description": "La tomate est rouge/rose vif, mûre et prête à consommer"
        }

    # IMMATURE - Vert dominant (G > R et G/R > 1.15)
    elif g > r and green_red_ratio > 1.15:
        return {
            "level": "Immature (Verte)",
            "percentage": 20,
            "color": "#4CAF50",
            "description": "La tomate est encore verte et non mûre"
        }

    # EN MATURATION - Valeurs proches (ratios entre 0.85 et 1.15)
    else:
        return {
            "level": "En Maturation",
            "percentage": 50,
            "color": "#FF9800",
            "description": "La tomate est en cours de maturation"
        }


def detect_orange_maturity(data):
    h_mean = data['h_mean']
    s_mean = data['s_mean']
    r = data['r_mean']
    g = data['g_mean']

    red_green_ratio = r / (g + 1)

    # MÛRE - Orange vif
    if 5 <= h_mean <= 25 and s_mean > 70 and red_green_ratio > 1.1:
        return {
            "level": "Mûre",
            "percentage": 95,
            "color": "#FF9800",
            "description": "L'orange est mûre, juteuse et prête à consommer"
        }

    # IMMATURE - Verte (le vert dominant est testé avant « en maturation » : les deux plages de teinte se chevauchent)
    elif h_mean > 40 and g > r * 1.1:
        return {
            "level": "Immature (Verte)",
            "percentage": 25,
            "color": "#4CAF50",
            "description": "L'orange est encore verte et immature"
        }

    # EN MATURATION - Jaune-vert à orange pâle
    elif 20 <= h_mean <= 45 and s_mean > 40:
        return {
            "level": "En Maturation",
            "percentage": 55,
            "color": "#FFC107",
            "description": "L'orange est en cours de maturation"
        }

    else:
        return {
            "level": "En Maturation",
            "percentage": 50,
            "color": "#FFA726",
            "description": "L'orange est en transition vers la maturité"
        }


def detect_mango_maturity(data):
    h_mean = data['h_mean']
    s_mean = data['s_mean']
    r = data['r_mean']
    g = data['g_mean']

    # IMMATURE - Verte
    if g > r * 1.05 or h_mean > 50:
        return {
            "level": "Immature (Verte)",
            "percentage": 25,
            "color": "#4CAF50",
            "description": "La mangue est encore verte et dure"
        }

    # MÛRE - Rouge/orange/jaune vif
    elif h_mean <= 30 and s_mean > 50:
        return {
            "level": "Mûre",
            "percentage": 90,
            "color": "#FF6F00",
            "description": "La mangue est mûre, sucrée et prête à consommer"
        }

    # EN MATURATION - Jaune-vert
    elif 30 <= h_mean <= 50 and s_mean > 30:
        return {
            "level": "En Maturation",
            "percentage": 60,
            "color": "#FFC107",
            "description": "La mangue commence à mûrir"
        }

    else:
        return {
            "level": "En Maturation",
            "percentage": 55,
            "color": "#FFB300",
            "description": "La mangue est en transition"
        }
