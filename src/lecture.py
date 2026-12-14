import glob
import os

import cv2
import easyocr
from ultralytics import YOLO

try:
    from src.redressement import redresser_plaque
    from src.segmentation import segmenter
except ImportError:
    from redressement import redresser_plaque
    from segmentation import segmenter

DOSSIER_IMAGES = "data/images/valid/images"
NB_IMAGES = 20
CHIFFRES = "0123456789"

# Références numéro/code des 20 premières plaques, relues visuellement sur les crops debug.
VERITE = {
    0: ("75876", "40"), 1: ("94687", "40"), 2: ("78338", "40"),
    3: ("61991", "1"),  4: ("61991", "1"),  5: ("5204", "8"),
    6: ("14259", "2"),  7: ("14259", "2"),  8: ("5204", "8"),
    9: ("14209", "40"), 10: ("1930", "75"), 11: ("34645", "40"),
    12: ("5940", "84"), 13: ("4943", "40"), 14: ("42801", "1"),
    15: ("5940", "84"), 16: ("43012", "40"), 17: ("43012", "40"),
    18: ("49454", "40"), 19: ("23980", "15"),
}


def boite_englobante(boites, haut, bas, marge=3):
    """Une boîte (x, y, w, h) qui entoure toutes les boîtes données."""
    x1 = min(b[0] for b in boites)
    x2 = max(b[0] + b[2] for b in boites)
    return x1 - marge, haut - marge, (x2 - x1) + 2 * marge, (bas - haut) + 2 * marge


def decouper(plaque, boite):
    x, y, w, h = boite
    x, y = max(0, x), max(0, y)
    return plaque[y : y + h, x : x + w]


def trouver_zones(plaque):
    """Retourne (boite_numero, boite_code, methode).
    Segmentation si elle semble fiable, sinon secours (bande centrale + pourcentages)."""
    resultat, methode_segmentation = segmenter(plaque)
    if resultat is not None and methode_segmentation == "ok":
        numero, (xl1, xl2), code, (haut, bas) = resultat
        h_bande = bas - haut
        if len(numero) >= 4 and len(code) >= 1 and (xl2 - xl1) >= 2.0 * h_bande:
            return (
                boite_englobante(numero, haut, bas),
                boite_englobante(code, haut, bas),
                "segmentation",
            )
    h, w = plaque.shape[:2]
    y_top = int(0.15 * h)
    h_zone = max(1, int(0.70 * h))
    return (
        (0, y_top, int(0.56 * w), h_zone),
        (int(0.74 * w), y_top, w - int(0.74 * w), h_zone),
        "secours",
    )


def preparer(zone_bgr):
    """Gris + contraste modéré + agrandissement adapté à la taille."""
    gris = cv2.cvtColor(zone_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gris)
    scale = 3.0 if gris.shape[0] < 25 else 2.0
    return cv2.resize(gris, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def lire_chiffres(reader, zone_bgr, longueur_max):
    if zone_bgr.size == 0:
        return ""

    image = preparer(zone_bgr)
    resultat = reader.readtext(
        image, detail=0, paragraph=False, allowlist=CHIFFRES
    )
    meilleur_texte = "".join(resultat).strip()
    if meilleur_texte.isdigit() and 1 <= len(meilleur_texte) <= longueur_max:
        return meilleur_texte
    meilleur_texte = ""

    gris = cv2.cvtColor(zone_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gris)
    _, otsu = cv2.threshold(
        gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, otsu_inverse = cv2.threshold(
        gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    variantes = []
    for masque in (otsu, otsu_inverse):
        variantes.append(
            cv2.resize(
                masque, None, fx=image.shape[1] / gris.shape[1],
                fy=image.shape[0] / gris.shape[0],
                interpolation=cv2.INTER_CUBIC,
            )
        )

    meilleure_confiance = 0.80
    for variante in variantes:
        lectures = reader.readtext(
            variante, detail=1, paragraph=False, allowlist=CHIFFRES
        )
        texte = "".join(lecture[1] for lecture in lectures).strip()
        if not texte.isdigit() or not 1 <= len(texte) <= longueur_max:
            continue
        confiance = sum(float(lecture[2]) for lecture in lectures) / len(lectures)
        if confiance > meilleure_confiance:
            meilleur_texte = texte
            meilleure_confiance = confiance

    return meilleur_texte


def coherent(numero, code):
    """Vérification simple : 1 à 5 chiffres pour le numéro, 1 à 2 pour le code."""
    return (
        numero.isdigit()
        and code.isdigit()
        and 1 <= len(numero) <= 5
        and 1 <= len(code) <= 2
    )


def main():
    model = YOLO("runs/detect/plate_model-4/weights/best.pt")
    reader = easyocr.Reader(["en"], gpu=False)
    chemins = sorted(glob.glob(os.path.join(DOSSIER_IMAGES, "*.jpg")))

    stats = {"segmentation": [0, 0], "secours": [0, 0]}  # [corrects, total]
    ok_num = ok_code = n = 0

    for chemin in chemins:
        if n >= NB_IMAGES:
            break
        img = cv2.imread(chemin)
        if img is None:
            continue
        h_img, w_img = img.shape[:2]

        res = model(chemin, verbose=False)[0]
        if len(res.boxes) == 0:
            continue

        x1, y1, x2, y2 = map(int, res.boxes[0].xyxy[0])
        pad = 8
        plaque = img[
            max(0, y1 - pad) : min(h_img, y2 + pad),
            max(0, x1 - pad) : min(w_img, x2 + pad),
        ]
        droite = redresser_plaque(plaque)[0]

        boite_num, boite_code, methode = trouver_zones(droite)
        numero = lire_chiffres(reader, decouper(droite, boite_num), 5)
        code = lire_chiffres(reader, decouper(droite, boite_code), 2)

        vn, vc = VERITE.get(n, (None, None))
        bon_num, bon_code = (numero == vn), (code == vc)
        ok_num += bon_num
        ok_code += bon_code
        stats[methode][1] += 1
        stats[methode][0] += bon_num and bon_code

        verdict = "OK" if (bon_num and bon_code) else f"attendu {vn} | {vc}"
        flag = "" if coherent(numero, code) else "  [INCOHÉRENT]"
        print(
            f"{n:02d} [{methode:12s}] {numero or '?'} | ? | {code or '?'}   {verdict}{flag}"
        )
        n += 1

    print(f"\nNuméro correct : {ok_num}/{n}   Code correct : {ok_code}/{n}")
    for m, (c, t) in stats.items():
        print(f"Plaques (numéro + code) correctes avec {m} : {c}/{t}")


if __name__ == "__main__":
    main()