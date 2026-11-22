# src/verifier_fuites.py
# Cherche des photos d'origine présentes dans plusieurs sous-ensembles (fuites).
# Le début du nom, avant ".rf.", identifie la photo d'origine ; ce qui suit est la copie modifiée.
import glob
import os


def photos_d_origine(split):
    noms = set()
    for chemin in glob.glob(f"data/images/{split}/images/*"):
        noms.add(os.path.basename(chemin).split(".rf.")[0])
    return noms


ensembles = {s: photos_d_origine(s) for s in ["train", "valid", "test"]}
for nom, photos in ensembles.items():
    print(f"{nom:6s}: {len(photos)} photos d'origine")

print()
for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
    communes = ensembles[a] & ensembles[b]
    print(f"{a} et {b} : {len(communes)} photos en commun")
    for nom in sorted(communes)[:5]:
        print("    ", nom)