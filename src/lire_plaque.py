import argparse
import csv
import glob
import os

import cv2
import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

try:
    from src.format_plaque import (
        LETTRES_OCR,
        LETTRES_PLAQUE,
        formater_plaque,
        verifier_coherence,
    )
    from src.segmentation import decouper, segmenter, trouver_lettre
    from src.segmentation_projection import segmenter as segmenter_projection
    from src.redressement import redresser_plaque as redresser_plaque_auto
except ImportError:
    from format_plaque import (
        LETTRES_OCR,
        LETTRES_PLAQUE,
        formater_plaque,
        verifier_coherence,
    )
    from segmentation import decouper, segmenter, trouver_lettre
    from segmentation_projection import segmenter as segmenter_projection
    from redressement import redresser_plaque as redresser_plaque_auto

CHIFFRES = "0123456789"
NORMALISER_LETTRE = {"ا": "أ", "إ": "أ", "آ": "أ"}
DOSSIER_IMAGES = os.path.join("data", "images", "valid", "images")
DOSSIER_SORTIE = os.path.join("runs", "ocr_valid")


def dessiner_texte_arabe(img_cv2, texte, position, couleur=(0, 255, 0)):
    img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    draw.text(position, texte, font=font, fill=couleur)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def preparer_zone(zone_bgr, scale=3.0, bord=0, appliquer_clahe=True):
    """Gris + contraste optionnel + agrandissement (+ bord blanc optionnel)."""
    gray = cv2.cvtColor(zone_bgr, cv2.COLOR_BGR2GRAY)
    if appliquer_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    enh = cv2.resize(gray, (0, 0), fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC)
    if bord > 0:
        enh = cv2.copyMakeBorder(enh, bord, bord, bord, bord,
                                 cv2.BORDER_CONSTANT, value=255)
    return enh


def _lire_chiffres_consensus(
    reader, zone_img, longueur_max, longueur_attendue, secours
):
    """Compare plusieurs prétraitements quand la segmentation donne la longueur."""
    if not 1 <= longueur_attendue <= longueur_max:
        return secours

    _, seuillage = cv2.threshold(
        zone_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, seuillage_inverse = cv2.threshold(
        zone_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    variantes = (
        ("brut", zone_img),
        ("otsu", seuillage),
        ("inverse", seuillage_inverse),
        ("clahe", clahe.apply(zone_img)),
        ("egalise", cv2.equalizeHist(zone_img)),
    )
    votes = {}
    confiances = {}

    for nom_variante, variante in variantes:
        for reconnaitre in (False, True):
            if reconnaitre:
                resultats = reader.recognize(
                    variante, allowlist=CHIFFRES, detail=1
                )
            else:
                resultats = reader.readtext(
                    variante, detail=1, paragraph=False, allowlist=CHIFFRES
                )
                resultats.sort(
                    key=lambda resultat: min(
                        point[0] for point in resultat[0]
                    )
                )

            chiffres = "".join(
                char
                for resultat in resultats
                for char in resultat[1]
                if char in CHIFFRES
            )
            if len(chiffres) != longueur_attendue or not resultats:
                continue

            confiance = sum(float(resultat[2]) for resultat in resultats) / len(
                resultats
            )
            votes.setdefault(chiffres, set()).add(nom_variante)
            confiances[chiffres] = max(confiances.get(chiffres, -1.0), confiance)

    if not votes:
        return secours
    return max(votes, key=lambda texte: (len(votes[texte]), confiances[texte]))


def lire_chiffres(reader, zone_img, longueur_max, longueur_attendue=None):
    """Lit les chiffres, avec vote des prétraitements si la longueur est connue."""
    if zone_img is None or zone_img.size == 0:
        return ""

    # 1. Passe directe (identique à la version d'origine, évite les régressions)
    resultats = reader.readtext(
        zone_img, detail=1, paragraph=False, allowlist=CHIFFRES
    )
    resultats.sort(key=lambda resultat: min(point[0] for point in resultat[0]))
    chiffres = "".join(
        char
        for resultat in resultats
        for char in resultat[1]
        if char in CHIFFRES
    )
    if 1 <= len(chiffres) <= longueur_max:
        if longueur_attendue is None:
            return chiffres
        return _lire_chiffres_consensus(
            reader, zone_img, longueur_max, longueur_attendue, chiffres
        )

    # 2. Repli avec bordure de fond (médiane) pour aider CRAFT sur les petits chiffres
    fond = int(np.median(zone_img))
    zone_bord = cv2.copyMakeBorder(
        zone_img, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=fond
    )
    resultats_bord = reader.readtext(
        zone_bord, detail=1, paragraph=False, allowlist=CHIFFRES
    )
    resultats_bord.sort(key=lambda resultat: min(point[0] for point in resultat[0]))
    chiffres_bord = "".join(
        char
        for resultat in resultats_bord
        for char in resultat[1]
        if char in CHIFFRES
    )
    if 1 <= len(chiffres_bord) <= longueur_max:
        if longueur_attendue is None:
            return chiffres_bord
        return _lire_chiffres_consensus(
            reader, zone_img, longueur_max, longueur_attendue, chiffres_bord
        )

    # 3. Dernier repli pour un chiffre isolé (ex. code régional "1", "2", "8")
    _, seuillage = cv2.threshold(
        zone_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    meilleur_texte = ""
    meilleure_confiance = -1.0
    for variante in (zone_img, seuillage):
        resultats_rec = reader.recognize(
            variante, allowlist=CHIFFRES, detail=1
        )
        for resultat in resultats_rec:
            chiffres_rec = "".join(char for char in resultat[1] if char in CHIFFRES)
            if not (1 <= len(chiffres_rec) <= longueur_max):
                continue
            confiance = float(resultat[2])
            if confiance > meilleure_confiance:
                meilleur_texte = chiffres_rec
                meilleure_confiance = confiance
    if longueur_attendue is None:
        return meilleur_texte
    return _lire_chiffres_consensus(
        reader, zone_img, longueur_max, longueur_attendue, meilleur_texte
    )


def lire_lettre(reader, zone_img):
    """Reconnaît une lettre isolée sur plusieurs prétraitements."""
    if zone_img is None or zone_img.size == 0:
        return ""

    _, seuillage = cv2.threshold(
        zone_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    meilleure_lettre = ""
    meilleure_confiance = -1.0
    for variante in (zone_img, seuillage):
        resultats = reader.recognize(
            variante, allowlist=LETTRES_OCR, detail=1
        )
        for resultat in resultats:
            lettres = [
                NORMALISER_LETTRE.get(char, char)
                for char in resultat[1]
                if NORMALISER_LETTRE.get(char, char) in LETTRES_PLAQUE
            ]
            if len(lettres) != 1:
                continue
            lettre = lettres[0]
            confiance = float(resultat[2])
            if confiance > meilleure_confiance:
                meilleure_lettre = lettre
                meilleure_confiance = confiance

    return meilleure_lettre


def extraire_zone_groupe(plaque, boites):
    """Recadre le groupe de caractères indiqué par les boîtes de segmentation."""
    if not boites:
        return None

    x1 = min(x for x, _, _, _ in boites)
    y1 = min(y for _, y, _, _ in boites)
    x2 = max(x + w for x, _, w, _ in boites)
    y2 = max(y + h for _, y, _, h in boites)
    return decouper(plaque, (x1, y1, x2 - x1, y2 - y1), marge=4)


def extraire_zone_lettre(plaque, segmentation, secours=False):
    """Recadre la lettre isolée par la segmentation."""
    hauteur, largeur = plaque.shape[:2]
    if segmentation is not None:
        _, x_lettre, _, bande = segmentation
        boite_lettre = trouver_lettre(
            plaque, x_lettre, bande, secours=secours
        )
        if boite_lettre is not None:
            x, y, w, h = boite_lettre
            crop = plaque[y : y + h, x : x + w]
            centre_lettre = x + w / 2
            if crop.size:
                if centre_lettre >= 0.75 * largeur:
                    zone_centrale = (
                        int(0.62 * largeur),
                        int(0.74 * largeur),
                    )
                    boite_secours = trouver_lettre(
                        plaque, zone_centrale, bande
                    )
                    if boite_secours is not None:
                        x_secours, y_secours, w_secours, h_secours = (
                            boite_secours
                        )
                        crop_secours = plaque[
                            y_secours : y_secours + h_secours,
                            x_secours : x_secours + w_secours,
                        ]
                        if crop_secours.size:
                            return crop_secours
                else:
                    return crop

    y1, y2 = int(0.12 * hauteur), int(0.85 * hauteur)
    return plaque[y1:y2, int(0.62 * largeur):int(0.74 * largeur)]


def segmenter_projection_pour_ocr(plaque):
    """Adapte les intervalles projetes au format de la segmentation OCR."""
    zones, bande, raison, _ = segmenter_projection(plaque)
    if zones is None or bande is None:
        return None, raison

    numero, lettre, code = zones
    haut, bas = bande
    hauteur = bas - haut
    if hauteur <= 0 or not lettre:
        return None, "bande ou zone lettre invalide"

    numero_boites = [
        (x1, haut, x2 - x1 + 1, hauteur) for x1, x2 in numero
    ]
    code_boites = [
        (x1, haut, x2 - x1 + 1, hauteur) for x1, x2 in code
    ]
    x_lettre = (lettre[0][0], lettre[0][1] + 1)
    return (numero_boites, x_lettre, code_boites, bande), raison


def main():
    parser = argparse.ArgumentParser(description="Lit les plaques d'un dossier d'images.")
    parser.add_argument(
        "--dossier",
        default=DOSSIER_IMAGES,
        help="Dossier contenant les images à traiter (par défaut : valid).",
    )
    parser.add_argument(
        "--sortie",
        default=DOSSIER_SORTIE,
        help="Dossier de sortie pour les résultats et visuels.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Nombre maximum d'images à traiter (par défaut : toutes).",
    )
    parser.add_argument(
        "--segmentation",
        choices=("contours", "projection"),
        default="contours",
        help="Méthode de segmentation à comparer (défaut : contours).",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être supérieur à zéro")

    dossier_images = args.dossier
    dossier_sortie = args.sortie

    if not os.path.isdir(dossier_images):
        raise FileNotFoundError(f"Dossier d'images introuvable : {dossier_images}")

    chemins = sorted(
        chemin
        for chemin in glob.glob(os.path.join(dossier_images, "*"))
        if os.path.isfile(chemin)
        and os.path.splitext(chemin)[1].lower() in (".jpg", ".jpeg", ".png")
    )
    if not chemins:
        raise FileNotFoundError(f"Aucune image trouvée dans : {dossier_images}")
    if args.limit is not None:
        chemins = chemins[:args.limit]

    os.makedirs(dossier_sortie, exist_ok=True)
    model = YOLO("runs/detect/plate_model-4/weights/best.pt")
    reader_en = easyocr.Reader(["en"], gpu=False)  # chiffres
    reader_ar = easyocr.Reader(["ar"], gpu=False)  # lettre
    segmenter_utilisee = (
        segmenter_projection_pour_ocr
        if args.segmentation == "projection"
        else segmenter
    )
    print(f"Segmentation utilisée : {args.segmentation}")

    lignes_csv = []
    nb_detectees = 0
    nb_coherentes = 0
    for index, image_path in enumerate(chemins, start=1):
        nom = os.path.basename(image_path)
        img = cv2.imread(image_path)
        if img is None:
            print(f"[{index}/{len(chemins)}] Image illisible : {nom}")
            lignes_csv.append([nom, "ILLISIBLE", "", "", "", "", "N/A"])
            continue

        h_img, w_img = img.shape[:2]
        resultat_detection = model(image_path, verbose=False)[0]
        if len(resultat_detection.boxes) == 0:
            print(f"[{index}/{len(chemins)}] Aucune plaque : {nom}")
            lignes_csv.append([nom, "NON", "", "", "", "", "N/A"])
            continue

        nb_detectees += 1
        box = resultat_detection.boxes[0]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        pad = 8
        x1_p, y1_p = max(0, x1 - pad), max(0, y1 - pad)
        x2_p, y2_p = min(w_img, x2 + pad), min(h_img, y2 + pad)

        crop_plaque = img[y1_p:y2_p, x1_p:x2_p]
        plaque, angle, _, _, raison_redressement, _ = redresser_plaque_auto(
            crop_plaque
        )
        hp, wp = plaque.shape[:2]
        segmentation, methode_segmentation = segmenter_utilisee(plaque)
        segmentation_lettre = segmentation
        longueur_code_attendue = None
        if (
            segmentation is not None
            and 4 <= len(segmentation[0]) <= 5
            and 1 <= len(segmentation[2]) <= 2
        ):
            longueur_code_attendue = len(segmentation[2])
        if methode_segmentation != "ok":
            segmentation = None
        if (
            segmentation is not None
            and 4 <= len(segmentation[0]) <= 5
            and 1 <= len(segmentation[2]) <= 2
        ):
            zone_numero = extraire_zone_groupe(plaque, segmentation[0])
            zone_code = extraire_zone_groupe(plaque, segmentation[2])
        else:
            y_haut, y_bas = int(0.12 * hp), int(0.88 * hp)
            zone_numero = plaque[y_haut:y_bas, : int(0.56 * wp)]
            zone_code = plaque[y_haut:y_bas, int(0.74 * wp):]

        crop_lettre = extraire_zone_lettre(
            plaque,
            segmentation_lettre,
            secours=methode_segmentation != "ok",
        )
        zone_milieu = preparer_zone(
            crop_lettre, scale=4.0, bord=20, appliquer_clahe=False
        )
        zone_gauche = preparer_zone(zone_numero, scale=3.0, bord=0)
        zone_droite = preparer_zone(zone_code, scale=3.0, bord=0)

        num = lire_chiffres(reader_en, zone_gauche, longueur_max=5)
        lettre = lire_lettre(reader_ar, zone_milieu)
        region = lire_chiffres(
            reader_en,
            zone_droite,
            longueur_max=2,
            longueur_attendue=longueur_code_attendue,
        )
        texte = formater_plaque(num, lettre, region)
        coherent = verifier_coherence(num, lettre, region)
        nb_coherentes += coherent
        print(
            f"[{index}/{len(chemins)}] {nom} "
            f"(redressement {angle:+.1f}°, {raison_redressement}) "
            f"-> {texte} [{'COHÉRENT' if coherent else 'À VÉRIFIER'}]"
        )

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        img = dessiner_texte_arabe(img, texte, (x1, max(0, y1 - 35)))
        chemin_prediction = os.path.join(dossier_sortie, f"pred_{nom}")
        if not cv2.imwrite(chemin_prediction, img):
            raise OSError(f"Impossible d'enregistrer : {chemin_prediction}")

        base = os.path.splitext(nom)[0]
        for suffixe, zone in (
            ("numero", zone_gauche),
            ("lettre", zone_milieu),
            ("code", zone_droite),
        ):
            chemin_debug = os.path.join(dossier_sortie, f"debug_{suffixe}_{base}.png")
            if not cv2.imwrite(chemin_debug, zone):
                raise OSError(f"Impossible d'enregistrer : {chemin_debug}")

        lignes_csv.append(
            [nom, "OUI", num, lettre, region, texte, "OUI" if coherent else "NON"]
        )

    chemin_csv = os.path.join(dossier_sortie, "resultats.csv")
    with open(chemin_csv, "w", newline="", encoding="utf-8-sig") as fichier:
        writer = csv.writer(fichier, delimiter=";")
        writer.writerow(
            [
                "Image",
                "Plaque détectée",
                "Numéro",
                "Lettre",
                "Code",
                "Résultat",
                "Format cohérent",
            ]
        )
        writer.writerows(lignes_csv)

    print(f"\nImages traitées : {len(chemins)}")
    print(f"Plaques détectées : {nb_detectees}/{len(chemins)}")
    print(f"Formats syntaxiquement cohérents : {nb_coherentes}/{nb_detectees}")
    print(f"Prédictions et CSV enregistrés dans : {dossier_sortie}")


if __name__ == "__main__":
    main()