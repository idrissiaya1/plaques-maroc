import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from src.redressement import redresser_plaque
    from src.segmentation import dessiner, segmenter
except ImportError:
    from redressement import redresser_plaque
    from segmentation import dessiner, segmenter

RACINE = Path(__file__).resolve().parents[1]


def vignette(image, titre, largeur=300, hauteur=190):
    """Place une image dans une case avec un titre lisible."""
    case = np.full((hauteur, largeur, 3), 255, dtype=np.uint8)
    cv2.putText(
        case, titre[:43], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1
    )
    contenu = image
    echelle = min(largeur / contenu.shape[1], (hauteur - 28) / contenu.shape[0])
    taille = (
        max(1, int(contenu.shape[1] * echelle)),
        max(1, int(contenu.shape[0] * echelle)),
    )
    contenu = cv2.resize(contenu, taille, interpolation=cv2.INTER_AREA)
    x = (largeur - contenu.shape[1]) // 2
    y = 25 + (hauteur - 25 - contenu.shape[0]) // 2
    case[y : y + contenu.shape[0], x : x + contenu.shape[1]] = contenu
    return case


def evaluer(annotations, dossier_images, chemin_modele, dossier_sortie):
    with annotations.open("r", encoding="utf-8-sig", newline="") as fichier:
        lignes = list(csv.DictReader(fichier))
    if not lignes:
        raise ValueError(f"Aucune annotation trouvée dans {annotations}")

    chemins = [dossier_images / ligne["image"] for ligne in lignes]
    absents = [chemin for chemin in chemins if not chemin.is_file()]
    if absents:
        raise FileNotFoundError(
            "Images annotées absentes : " + ", ".join(str(p) for p in absents)
        )

    dossier_sortie.mkdir(parents=True, exist_ok=True)
    dossier_vues = dossier_sortie / "images"
    dossier_vues.mkdir(exist_ok=True)
    modele = YOLO(str(chemin_modele))
    resultats = []
    vignettes = []

    for index, (ligne, chemin_image) in enumerate(zip(lignes, chemins), start=1):
        image = cv2.imread(str(chemin_image))
        if image is None:
            raise ValueError(f"Image illisible : {chemin_image}")
        hauteur, largeur = image.shape[:2]
        detection = modele(str(chemin_image), verbose=False)[0]
        numero_trouve = ""
        code_trouve = ""
        methode = "aucune plaque"

        if len(detection.boxes) == 0:
            vue = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        else:
            x1, y1, x2, y2 = map(int, detection.boxes[0].xyxy[0])
            marge = 8
            plaque = image[
                max(0, y1 - marge) : min(hauteur, y2 + marge),
                max(0, x1 - marge) : min(largeur, x2 + marge),
            ]
            if plaque.size == 0:
                raise ValueError(f"Crop de plaque vide : {chemin_image}")

            plaque, *_ = redresser_plaque(plaque)
            segmentation, methode = segmenter(plaque)
            vue = dessiner(plaque, segmentation, None)
            if segmentation is not None:
                numero, _, code, _ = segmentation
                numero_trouve = len(numero)
                code_trouve = len(code)

        numero_attendu = int(ligne["numero"])
        code_attendu = int(ligne["code"])
        numero_ok = numero_trouve != "" and numero_trouve == numero_attendu
        code_ok = code_trouve != "" and code_trouve == code_attendu
        titre = (
            f"{index:02d} {chemin_image.stem[-23:]} "
            f"N {numero_trouve or '?'}/{numero_attendu} "
            f"C {code_trouve or '?'}/{code_attendu}"
        )
        vue = cv2.copyMakeBorder(
            vue, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        cv2.putText(
            vue, titre[:95], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (0, 0, 0), 1,
        )
        chemin_vue = dossier_vues / f"segmentation_{index:02d}.jpg"
        if not cv2.imwrite(str(chemin_vue), vue):
            raise OSError(f"Impossible d'écrire l'image : {chemin_vue}")

        resultats.append(
            {
                "image": ligne["image"],
                "numero_attendu": numero_attendu,
                "numero_detecte": numero_trouve,
                "numero_conforme": numero_ok,
                "code_attendu": code_attendu,
                "code_detecte": code_trouve,
                "code_conforme": code_ok,
                "methode": methode,
            }
        )
        vignettes.append(vignette(vue, titre))
        print(
            f"{index:02d}/{len(lignes)} {chemin_image.name}: "
            f"numero {numero_trouve or '?'}/{numero_attendu}, "
            f"code {code_trouve or '?'}/{code_attendu} ({methode})"
        )

    chemin_csv = dossier_sortie / "resultats.csv"
    champs = list(resultats[0])
    with chemin_csv.open("w", encoding="utf-8-sig", newline="") as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=champs)
        ecrivain.writeheader()
        ecrivain.writerows(resultats)

    colonnes = 4
    while len(vignettes) % colonnes:
        vignettes.append(np.full_like(vignettes[0], 255))
    mosaique = np.vstack(
        [
            np.hstack(vignettes[i : i + colonnes])
            for i in range(0, len(vignettes), colonnes)
        ]
    )
    chemin_mosaique = dossier_sortie / "montage_segmentation.png"
    if not cv2.imwrite(str(chemin_mosaique), mosaique):
        raise OSError(f"Impossible d'écrire l'image : {chemin_mosaique}")

    numero_correct = sum(r["numero_conforme"] for r in resultats)
    code_correct = sum(r["code_conforme"] for r in resultats)
    deux_corrects = sum(
        r["numero_conforme"] and r["code_conforme"] for r in resultats
    )
    echecs = sum(
        r["numero_detecte"] == "" or r["code_detecte"] == "" for r in resultats
    )
    print(
        f"\nBilan: numero {numero_correct}/{len(resultats)}, "
        f"code {code_correct}/{len(resultats)}, "
        f"deux comptages conformes {deux_corrects}/{len(resultats)}, "
        f"segmentation/detection incomplete {echecs}/{len(resultats)}."
    )
    print(f"CSV: {chemin_csv}")
    print(f"Montage: {chemin_mosaique}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare les comptages de segmentation aux 51 annotations."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=RACINE / "data" / "verite_terrain.csv",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=RACINE / "data" / "images" / "valid" / "images",
    )
    parser.add_argument(
        "--modele",
        type=Path,
        default=RACINE / "runs" / "detect" / "plate_model-4" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--sortie",
        type=Path,
        default=RACINE / "runs" / "evaluation_segmentation_51",
    )
    args = parser.parse_args()
    evaluer(args.annotations, args.images, args.modele, args.sortie)


if __name__ == "__main__":
    main()
