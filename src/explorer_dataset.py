# Compte les images et affiche 6 plaques avec leurs annotations.
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

RACINE = "data/images"
EXTENSIONS_IMAGE = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
DOSSIER_APERCU = "figures/dataset"


def lister_images(split):
    """Liste les images d'un split sans inclure les fichiers d'annotation."""
    chemins = []
    for extension in EXTENSIONS_IMAGE:
        chemins.extend(
            glob.glob(os.path.join(RACINE, split, "images", extension))
        )
    return sorted(set(chemins))


def lire_boite(chemin_image):
    """Lit les annotations YOLO rectangle/polygone en points pixel."""
    split_dir = os.path.dirname(os.path.dirname(chemin_image))
    nom = os.path.splitext(os.path.basename(chemin_image))[0]
    chemin_label = os.path.join(split_dir, "labels", nom + ".txt")

    img = cv2.imread(chemin_image)
    if img is None:
        raise ValueError(f"Image illisible : {chemin_image}")
    if not os.path.isfile(chemin_label):
        raise FileNotFoundError(f"Annotation introuvable : {chemin_label}")

    h, w = img.shape[:2]
    annotations = []
    with open(chemin_label, encoding="utf-8") as f:
        for numero_ligne, ligne in enumerate(f, start=1):
            champs = ligne.split()
            if not champs:
                continue
            try:
                valeurs = [float(valeur) for valeur in champs]
            except ValueError as exc:
                raise ValueError(
                    f"Valeur non numerique dans {chemin_label}, ligne "
                    f"{numero_ligne}"
                ) from exc

            coordonnees = valeurs[1:]
            if len(coordonnees) == 4:
                xc, yc, largeur, hauteur = coordonnees
                points = np.array(
                    [
                        [xc - largeur / 2, yc - hauteur / 2],
                        [xc + largeur / 2, yc - hauteur / 2],
                        [xc + largeur / 2, yc + hauteur / 2],
                        [xc - largeur / 2, yc + hauteur / 2],
                    ],
                    dtype=float,
                )
            elif len(coordonnees) >= 6 and len(coordonnees) % 2 == 0:
                points = np.asarray(coordonnees, dtype=float).reshape(-1, 2)
            else:
                raise ValueError(
                    f"Annotation YOLO invalide dans {chemin_label}, ligne "
                    f"{numero_ligne}"
                )

            if not np.isfinite(points).all():
                raise ValueError(
                    f"Coordonnees non finies dans {chemin_label}, ligne "
                    f"{numero_ligne}"
                )
            points[:, 0] = np.clip(points[:, 0], 0, 1) * (w - 1)
            points[:, 1] = np.clip(points[:, 1], 0, 1) * (h - 1)
            annotations.append(np.rint(points).astype(np.int32).reshape(-1, 1, 2))

    return img, annotations


def main():
    for split in ("train", "valid", "test"):
        print(f"{split} : {len(lister_images(split))} images")

    images = lister_images("train")[:6]
    if not images:
        raise FileNotFoundError(f"Aucune image trouvee dans {RACINE}/train/images")

    figure, axes = plt.subplots(2, 3, figsize=(12, 6))
    for axe in axes.flat:
        axe.axis("off")

    for axe, chemin in zip(axes.flat, images):
        img, annotations = lire_boite(chemin)
        for points in annotations:
            cv2.polylines(img, [points], True, (0, 255, 0), 3)
        axe.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axe.set_title(os.path.basename(chemin)[:25], fontsize=8)

    figure.tight_layout()
    backend = plt.get_backend().lower()
    if backend in {"agg", "cairo", "pdf", "ps", "svg", "template"}:
        os.makedirs(DOSSIER_APERCU, exist_ok=True)
        sortie = os.path.join(DOSSIER_APERCU, "annotations_train.png")
        figure.savefig(sortie, dpi=150)
        print(f"Apercu sauvegarde : {sortie}")
    else:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
