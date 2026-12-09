"""Extension (étape 7) : comparaison de deux moteurs d'OCR, EasyOCR et Tesseract.

La chaîne est identique pour les deux moteurs : détection YOLO, redressement
automatique, segmentation par contours et prétraitement des zones sont repris
de ``lire_plaque.py``. Seule l'étape 5 (reconnaissance) change.

Les deux moteurs exposent la même signature :
    lire_easyocr(zones)   -> (numero, lettre, code)
    lire_tesseract(zones) -> (numero, lettre, code)

Mesures produites, sur les images annotées de ``data/verite_terrain.csv`` :
- lettre exacte (toutes les lignes annotées) ;
- numéro, code, numéro+code et plaque entière exacts, et précision par
  caractère (numéro + code) sur les 20 plaques transcrites dans ``lecture.py`` ;
- temps moyen de reconnaissance par plaque ;
- taux de lectures « douteuses » (format jugé incohérent).

Prérequis Tesseract (Windows) : installer Tesseract-OCR avec la langue arabe
(``ara``) ; ou placer ara.traineddata et eng.traineddata dans
``plaques-maroc/tessdata/``. Si l'exécutable n'est pas dans le PATH, donner son chemin avec
``--tesseract`` ou la variable d'environnement ``TESSERACT_CMD``.

Exemple :
    python src/comparer_ocr.py
    python src/comparer_ocr.py --limit 20 --moteurs easyocr tesseract
"""

import argparse
import csv
import os
import shutil
import time

import cv2

try:
    from src.format_plaque import formater_plaque, verifier_coherence
    from src.lire_plaque import (
        CHIFFRES,
        LETTRES_PLAQUE,
        NORMALISER_LETTRE,
        extraire_zone_groupe,
        extraire_zone_lettre,
        lire_chiffres,
        lire_lettre,
        preparer_zone,
    )
    from src.redressement import redresser_plaque as redresser_plaque_auto
    from src.segmentation import segmenter
except ImportError:
    from format_plaque import formater_plaque, verifier_coherence
    from lire_plaque import (
        CHIFFRES,
        LETTRES_PLAQUE,
        NORMALISER_LETTRE,
        extraire_zone_groupe,
        extraire_zone_lettre,
        lire_chiffres,
        lire_lettre,
        preparer_zone,
    )
    from redressement import redresser_plaque as redresser_plaque_auto
    from segmentation import segmenter

DOSSIER_IMAGES = os.path.join("data", "images", "valid", "images")
VERITE_TERRAIN = os.path.join("data", "verite_terrain.csv")
DOSSIER_SORTIE = os.path.join("runs", "comparaison_ocr")
MODELE_YOLO = os.path.join("runs", "detect", "plate_model-4", "weights", "best.pt")
CHEMIN_TESSERACT_WINDOWS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Dossier local des langues Tesseract (ara + eng), prioritaire s'il existe.
DOSSIER_TESSDATA = "tessdata"

# Noms de lettres utilisés dans verite_terrain.csv -> caractère arabe.
NOM_VERS_LETTRE = {
    "alif": "أ",
    "ba": "ب",
    "dal": "د",
    "ha": "ه",
    "waw": "و",
    "ta": "ط",
    "chin": "ش",
    "jim": "ج",
}

# Transcriptions numéro/code relues visuellement (mêmes références que
# src/lecture.py), indexées dans l'ordre des lignes de verite_terrain.csv.
VERITE_NUMERO_CODE = {
    0: ("75876", "40"), 1: ("94687", "40"), 2: ("78338", "40"),
    3: ("61991", "1"), 4: ("61991", "1"), 5: ("5204", "8"),
    6: ("14259", "2"), 7: ("14259", "2"), 8: ("5204", "8"),
    9: ("14209", "40"), 10: ("1930", "75"), 11: ("34645", "40"),
    12: ("5940", "84"), 13: ("4943", "40"), 14: ("42801", "1"),
    15: ("5940", "84"), 16: ("43012", "40"), 17: ("43012", "40"),
    18: ("49454", "40"), 19: ("23980", "15"),
}


# ---------------------------------------------------------------------------
# Étapes 1 à 4 communes : localisation, redressement, segmentation, zones
# ---------------------------------------------------------------------------

def extraire_zones(model, chemin_image):
    """Reproduit la chaîne de lire_plaque.py jusqu'aux zones prétraitées.

    Retourne un dict (zones numéro / lettre / code + longueur de code attendue)
    ou None si aucune plaque n'est détectée.
    """
    img = cv2.imread(chemin_image)
    if img is None:
        return None
    h_img, w_img = img.shape[:2]
    detection = model(chemin_image, verbose=False)[0]
    if len(detection.boxes) == 0:
        return None

    x1, y1, x2, y2 = map(int, detection.boxes[0].xyxy[0])
    pad = 8
    crop_plaque = img[
        max(0, y1 - pad) : min(h_img, y2 + pad),
        max(0, x1 - pad) : min(w_img, x2 + pad),
    ]
    plaque = redresser_plaque_auto(crop_plaque)[0]
    hp, wp = plaque.shape[:2]

    segmentation, methode = segmenter(plaque)
    segmentation_lettre = segmentation
    longueur_code_attendue = None
    if (
        segmentation is not None
        and 4 <= len(segmentation[0]) <= 5
        and 1 <= len(segmentation[2]) <= 2
    ):
        longueur_code_attendue = len(segmentation[2])
    if methode != "ok":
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
        plaque, segmentation_lettre, secours=methode != "ok"
    )
    return {
        "numero": preparer_zone(zone_numero, scale=3.0, bord=0),
        "lettre": preparer_zone(
            crop_lettre, scale=4.0, bord=20, appliquer_clahe=False
        ),
        "code": preparer_zone(zone_code, scale=3.0, bord=0),
        "longueur_code": longueur_code_attendue,
    }


# ---------------------------------------------------------------------------
# Étape 5 interchangeable : deux moteurs, même signature, même format de sortie
# ---------------------------------------------------------------------------

class MoteurEasyOCR:
    nom = "easyocr"

    def __init__(self):
        import easyocr

        self.reader_en = easyocr.Reader(["en"], gpu=False)
        self.reader_ar = easyocr.Reader(["ar"], gpu=False)

    def lire(self, zones):
        numero = lire_chiffres(self.reader_en, zones["numero"], longueur_max=5)
        lettre = lire_lettre(self.reader_ar, zones["lettre"])
        code = lire_chiffres(
            self.reader_en,
            zones["code"],
            longueur_max=2,
            longueur_attendue=zones["longueur_code"],
        )
        return numero, lettre, code


class MoteurTesseract:
    nom = "tesseract"

    def __init__(self, chemin_exe=None, dossier_tessdata=None):
        import pytesseract

        chemin = (
            chemin_exe
            or os.environ.get("TESSERACT_CMD")
            or shutil.which("tesseract")
            or (
                CHEMIN_TESSERACT_WINDOWS
                if os.path.isfile(CHEMIN_TESSERACT_WINDOWS)
                else None
            )
        )
        if chemin is None:
            raise RuntimeError(
                "Tesseract introuvable. Installe Tesseract-OCR (avec la langue "
                "arabe) puis relance, ou indique le chemin avec --tesseract."
            )
        pytesseract.pytesseract.tesseract_cmd = chemin
        self.pytesseract = pytesseract
        dossier = dossier_tessdata or (
            DOSSIER_TESSDATA if os.path.isdir(DOSSIER_TESSDATA) else None
        )
        if dossier:
            # Variable d'environnement plutôt que --tessdata-dir : évite les
            # problèmes de guillemets dans les chemins Windows.
            os.environ["TESSDATA_PREFIX"] = os.path.abspath(dossier)
        langues = set(pytesseract.get_languages(config=""))
        self.arabe_disponible = "ara" in langues
        if not self.arabe_disponible:
            print(
                "[AVERTISSEMENT] Langue 'ara' absente de Tesseract : "
                "la lettre arabe ne sera pas lue (ajoute ara.traineddata)."
            )

    def _texte(self, image, config, langue="eng"):
        return self.pytesseract.image_to_string(image, lang=langue, config=config)

    def _chiffres(self, zone, longueur_max):
        """Ligne de chiffres (psm 7), puis repli sur l'image binarisée Otsu."""
        if zone is None or zone.size == 0:
            return ""
        config = f"--psm 7 -c tessedit_char_whitelist={CHIFFRES}"
        _, otsu = cv2.threshold(zone, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for variante in (zone, otsu):
            texte = "".join(c for c in self._texte(variante, config) if c in CHIFFRES)
            if 1 <= len(texte) <= longueur_max:
                return texte
        return ""

    def _lettre(self, zone):
        """Caractère isolé (psm 10) en arabe, filtré sur les lettres de plaque."""
        if not self.arabe_disponible or zone is None or zone.size == 0:
            return ""
        _, otsu = cv2.threshold(zone, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for variante in (zone, otsu):
            brut = self._texte(variante, "--psm 10", langue="ara")
            lettres = [
                NORMALISER_LETTRE.get(c, c)
                for c in brut
                if NORMALISER_LETTRE.get(c, c) in LETTRES_PLAQUE
            ]
            if len(lettres) == 1:
                return lettres[0]
        return ""

    def lire(self, zones):
        numero = self._chiffres(zones["numero"], longueur_max=5)
        lettre = self._lettre(zones["lettre"])
        code = self._chiffres(zones["code"], longueur_max=2)
        return numero, lettre, code


def creer_moteur(nom, chemin_tesseract=None, dossier_tessdata=None):
    if nom == "easyocr":
        return MoteurEasyOCR()
    if nom == "tesseract":
        return MoteurTesseract(chemin_tesseract, dossier_tessdata)
    raise ValueError(f"Moteur inconnu : {nom}")


# ---------------------------------------------------------------------------
# Mesures
# ---------------------------------------------------------------------------

def distance_edition(a, b):
    """Distance de Levenshtein (insertions, suppressions, substitutions)."""
    precedente = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        courante = [i]
        for j, cb in enumerate(b, start=1):
            courante.append(
                min(
                    precedente[j] + 1,
                    courante[j - 1] + 1,
                    precedente[j - 1] + (ca != cb),
                )
            )
        precedente = courante
    return precedente[-1]


def charger_verite(chemin):
    with open(chemin, newline="", encoding="utf-8-sig") as fichier:
        return list(csv.DictReader(fichier))


def pourcentage(ok, total):
    return f"{ok}/{total} ({100 * ok / total:.1f} %)" if total else "n/a"


def main():
    parser = argparse.ArgumentParser(description="Compare EasyOCR et Tesseract.")
    parser.add_argument("--dossier", default=DOSSIER_IMAGES)
    parser.add_argument("--verite", default=VERITE_TERRAIN)
    parser.add_argument("--sortie", default=DOSSIER_SORTIE)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Nombre maximum d'images annotées à traiter (défaut : toutes).",
    )
    parser.add_argument(
        "--moteurs", nargs="+", default=["easyocr", "tesseract"],
        choices=("easyocr", "tesseract"),
    )
    parser.add_argument("--tesseract", default=None, help="Chemin de tesseract.exe")
    parser.add_argument(
        "--tessdata", default=None,
        help="Dossier des langues Tesseract (défaut : ./tessdata s'il existe).",
    )
    args = parser.parse_args()

    from ultralytics import YOLO

    verite = charger_verite(args.verite)
    if args.limit is not None:
        verite = verite[: args.limit]
    os.makedirs(args.sortie, exist_ok=True)

    model = YOLO(MODELE_YOLO)
    moteurs = [creer_moteur(nom, args.tesseract, args.tessdata) for nom in args.moteurs]

    # Les zones sont extraites une seule fois : les deux moteurs lisent
    # exactement les mêmes images prétraitées.
    print("Extraction des zones (commune aux moteurs)...")
    zones_par_ligne = []
    for index, ligne in enumerate(verite):
        chemin = os.path.join(args.dossier, ligne["image"])
        zones = extraire_zones(model, chemin) if os.path.isfile(chemin) else None
        zones_par_ligne.append(zones)
        etat = "ok" if zones else "plaque non détectée / image absente"
        print(f"  [{index + 1}/{len(verite)}] {ligne['image'][:40]} : {etat}")

    lignes_csv = []
    synthese = []
    for moteur in moteurs:
        stats = {
            "detectees": 0, "lettre_ok": 0, "lettre_total": 0,
            "num_ok": 0, "code_ok": 0, "paire_ok": 0, "plaque_ok": 0,
            "ref_total": 0, "car_erreurs": 0, "car_total": 0,
            "douteuses": 0, "temps": 0.0,
        }
        print(f"\n=== Moteur : {moteur.nom} ===")
        for index, (ligne, zones) in enumerate(zip(verite, zones_par_ligne)):
            lettre_attendue = NOM_VERS_LETTRE.get(ligne["lettre"].strip().lower())
            reference = VERITE_NUMERO_CODE.get(index)
            if zones is None:
                numero = lettre = code = ""
                duree = 0.0
            else:
                stats["detectees"] += 1
                debut = time.perf_counter()
                numero, lettre, code = moteur.lire(zones)
                duree = time.perf_counter() - debut
                stats["temps"] += duree
                if not verifier_coherence(numero, lettre, code):
                    stats["douteuses"] += 1

            if lettre_attendue:
                stats["lettre_total"] += 1
                stats["lettre_ok"] += lettre == lettre_attendue

            num_ok = code_ok = plaque_ok = None
            if reference is not None:
                ref_num, ref_code = reference
                num_ok, code_ok = numero == ref_num, code == ref_code
                plaque_ok = num_ok and code_ok and lettre == lettre_attendue
                stats["ref_total"] += 1
                stats["num_ok"] += num_ok
                stats["code_ok"] += code_ok
                stats["paire_ok"] += num_ok and code_ok
                stats["plaque_ok"] += plaque_ok
                stats["car_erreurs"] += distance_edition(numero, ref_num)
                stats["car_erreurs"] += distance_edition(code, ref_code)
                stats["car_total"] += len(ref_num) + len(ref_code)

            texte = formater_plaque(numero, lettre, code)
            print(f"  {index:02d} {texte}  ({duree * 1000:.0f} ms)")
            lignes_csv.append([
                moteur.nom, index, ligne["image"], numero, lettre, code, texte,
                lettre_attendue or "",
                "" if reference is None else f"{reference[0]} | {reference[1]}",
                "" if plaque_ok is None else ("OUI" if plaque_ok else "NON"),
                "OUI" if verifier_coherence(numero, lettre, code) else "NON",
                f"{duree * 1000:.1f}",
            ])

        precision_car = (
            1 - stats["car_erreurs"] / stats["car_total"] if stats["car_total"] else 0
        )
        synthese.append([
            moteur.nom,
            pourcentage(stats["num_ok"], stats["ref_total"]),
            pourcentage(stats["code_ok"], stats["ref_total"]),
            f"{100 * precision_car:.1f} %",
            pourcentage(stats["lettre_ok"], stats["lettre_total"]),
            pourcentage(stats["plaque_ok"], stats["ref_total"]),
            f"{1000 * stats['temps'] / max(1, stats['detectees']):.0f} ms",
            pourcentage(stats["douteuses"], stats["detectees"]),
        ])

    entetes = [
        "Moteur", "Numéro exact", "Code exact", "Précision caractère (num+code)",
        "Lettre exacte", "Plaque entière exacte", "Temps moyen / plaque",
        "Lectures douteuses",
    ]
    chemin_detail = os.path.join(args.sortie, "resultats_par_image.csv")
    with open(chemin_detail, "w", newline="", encoding="utf-8-sig") as fichier:
        writer = csv.writer(fichier, delimiter=";")
        writer.writerow([
            "Moteur", "Indice", "Image", "Numéro", "Lettre", "Code", "Résultat",
            "Lettre attendue", "Référence numéro | code", "Plaque exacte",
            "Format cohérent", "Temps (ms)",
        ])
        writer.writerows(lignes_csv)

    chemin_tableau = os.path.join(args.sortie, "tableau_comparatif.csv")
    with open(chemin_tableau, "w", newline="", encoding="utf-8-sig") as fichier:
        writer = csv.writer(fichier, delimiter=";")
        writer.writerow(entetes)
        writer.writerows(synthese)

    chemin_md = os.path.join(args.sortie, "tableau_comparatif.md")
    with open(chemin_md, "w", encoding="utf-8") as fichier:
        fichier.write("| " + " | ".join(entetes) + " |\n")
        fichier.write("|" + "---|" * len(entetes) + "\n")
        for ligne in synthese:
            fichier.write("| " + " | ".join(ligne) + " |\n")
        fichier.write(
            f"\nNuméro, code, précision caractère et plaque entière : "
            f"{min(len(verite), len(VERITE_NUMERO_CODE))} plaques transcrites. "
            f"Lettre : {len(verite)} lignes de verite_terrain.csv. "
            "Temps : reconnaissance seule (zones déjà extraites), CPU.\n"
        )

    print("\n=== TABLEAU COMPARATIF ===")
    for nom, valeur in zip(entetes, zip(*synthese)):
        print(f"{nom:32s}: " + "   ".join(valeur))
    print(f"\nRésultats enregistrés dans : {args.sortie}")


if __name__ == "__main__":
    main()
