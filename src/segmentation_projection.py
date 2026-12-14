import glob
import os

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from src.redressement import binariser, redresser_plaque
    from src.segmentation import (
        corriger_groupes_projection,
        projeter_boites,
        segmenter as segmenter_contours,
    )
except ImportError:
    from redressement import binariser, redresser_plaque
    from segmentation import (
        corriger_groupes_projection,
        projeter_boites,
        segmenter as segmenter_contours,
    )

DOSSIER_IMAGES = "data/images/valid/images"
DOSSIER_SORTIE = "figures/segmentation_projection"
MODELE = "runs/detect/plate_model-4/weights/best.pt"
NB_IMAGES = 20


def segmenter(plaque):
    """Repere les zones, puis affine chaque caractere par projection verticale."""
    resultat, raison_base = segmenter_contours(plaque)
    if resultat is None:
        return None, None, raison_base, None

    numero, x_lettre, code, bande = resultat
    binaire = binariser(plaque)
    numero_projete = projeter_boites(numero, binaire, bande)
    code_projete = projeter_boites(code, binaire, bande)
    if numero_projete is None or code_projete is None:
        return None, bande, "projection vide dans une zone de caracteres", binaire

    numero_projete, code_projete = corriger_groupes_projection(
        numero_projete, code_projete, binaire, bande
    )
    lettre = [[x_lettre[0], x_lettre[1] - 1]]
    zones = (numero_projete, lettre, code_projete)
    return zones, bande, raison_base, binaire


def assembler(plaque, bande, zones, binaire):
    """Affiche les coupures projetees; la lettre est encadree en rouge."""
    vue = plaque.copy()
    if bande is not None:
        haut, bas = bande
        if zones is None:
            cv2.line(vue, (0, haut), (vue.shape[1], haut), (0, 255, 255), 1)
            cv2.line(vue, (0, bas), (vue.shape[1], bas), (0, 255, 255), 1)
        else:
            couleurs = ((255, 0, 0), (0, 0, 255), (0, 200, 0))
            for groupe, couleur in zip(zones, couleurs):
                for x1, x2 in groupe:
                    cv2.rectangle(vue, (x1, haut), (x2, bas), couleur, 1)

    vue = cv2.resize(vue, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    if binaire is None:
        return vue
    masque = cv2.resize(binaire, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    masque = cv2.cvtColor(masque, cv2.COLOR_GRAY2BGR)
    return np.vstack([vue, masque])


def main():
    os.makedirs(DOSSIER_SORTIE, exist_ok=True)
    model = YOLO(MODELE)
    chemins = sorted(glob.glob(os.path.join(DOSSIER_IMAGES, "*.jpg")))[:NB_IMAGES]
    localisees = 0

    for index, chemin in enumerate(chemins):
        img = cv2.imread(chemin)
        if img is None:
            print(f"{index:02d}  image illisible : {os.path.basename(chemin)}")
            continue

        resultat = model.predict(chemin, verbose=False)[0]
        if resultat.boxes is None or len(resultat.boxes) == 0:
            print(f"{index:02d}  aucune plaque : {os.path.basename(chemin)}")
            continue

        meilleur = int(resultat.boxes.conf.argmax().item())
        x1, y1, x2, y2 = [
            int(coord) for coord in resultat.boxes.xyxy[meilleur].cpu().tolist()
        ]
        h_img, w_img = img.shape[:2]
        marge = 8
        plaque = img[
            max(0, y1 - marge) : min(h_img, y2 + marge),
            max(0, x1 - marge) : min(w_img, x2 + marge),
        ]
        if plaque.size == 0:
            print(f"{index:02d}  zone plaque vide : {os.path.basename(chemin)}")
            continue

        localisees += 1
        droite, angle, _, _, raison_angle, _ = redresser_plaque(plaque)
        zones, bande, raison, binaire = segmenter(droite)
        if zones is None:
            print(f"{index:02d}  echec : {raison}")
        else:
            numero, lettre, code = zones
            suffixe = f" | repere: {raison}" if raison != "ok" else ""
            print(
                f"{index:02d}  numero {len(numero)} | lettre {len(lettre)} | "
                f"code {len(code)} | angle {angle:+.1f} ({raison_angle}){suffixe}"
            )

        sortie = os.path.join(DOSSIER_SORTIE, f"plaque_{index:02d}.png")
        cv2.imwrite(sortie, assembler(droite, bande, zones, binaire))

    print(
        f"{len(chemins)} images examinees, {localisees} plaques localisees; "
        f"resultats dans {DOSSIER_SORTIE}"
    )


if __name__ == "__main__":
    main()
