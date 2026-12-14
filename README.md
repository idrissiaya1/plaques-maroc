# Reconnaissance des plaques d'immatriculation marocaines

Mini-projet du module Vision par Ordinateur (FST Mohammedia), sujet 15.

Le programme localise une plaque marocaine sur une photo de véhicule et la lit
au format `numéro | lettre | code`, par exemple `75876 | أ | 40`.

## Résultats principaux

| Mesure | Ensemble | Résultat |
|---|---|---|
| Localisation correcte (IoU ≥ 0,5) | test, 54 images | 54/54 (100 %) |
| Localisation correcte (IoU ≥ 0,5) | valid, 213 images | 212/213 (99,5 %) |
| Segmentation (comptage numéro + code) | 51 images annotées | 50/51 (98,0 %) |
| Lettre arabe exacte | 51 images annotées | 41/51 (80,4 %) |
| Plaque entière exacte | 20 plaques transcrites | 15/20 (75 %) |
| Précision par caractère (numéro + code) | 20 plaques transcrites | 96,1 % |

Ces scores ont été recalculés le 13 décembre 2026 avec l'alphabet corrigé et
le contrôle du code régional (1 à 89), sur les 213 images de valid : ils sont
inchangés. Seule la part de formats cohérents baisse, de 199/212 à 195/212
(92,0 %), car le contrôle du code est plus strict. La comparaison avec
Tesseract ci-dessous a aussi été relancée (les temps varient selon la
charge du PC).

Extension : comparaison EasyOCR / Tesseract sur la même chaîne.

| Moteur | Plaque entière | Lettre arabe | Temps / plaque (CPU) |
|---|---|---|---|
| EasyOCR | 15/20 (75 %) | 41/51 (80,4 %) | 4,24 s |
| Tesseract | 0/20 (0 %) | 14/51 (27,5 %) | 0,82 s |

Le détail des mesures et leur analyse sont dans le rapport (`rapport/`).

## Méthode

1. **Localisation** : YOLOv8n affiné sur le dataset (50 époques, images 640 px).
2. **Redressement** : angle estimé par une droite passant par les caractères,
   sinon par les lignes de Hough ; rotation affine.
3. **Segmentation** : contours et projection verticale locale pour séparer
   numéro, lettre et code ; zones de secours si elle échoue.
4. **Prétraitement** : niveaux de gris, CLAHE, agrandissement ×3 (chiffres)
   ou ×4 (lettre).
5. **Reconnaissance** : EasyOCR avec listes blanches et vote sur
   cinq prétraitements.
6. **Format et cohérence** : 1 à 5 chiffres | une lettre autorisée sur les
   plaques standard | code régional de 1 à 89 sans zéro initial, sinon
   lecture marquée « à vérifier ».

## Installation

Python 3.10 ou plus récent, sous Windows.

```bash
git clone https://github.com/idrissiaya1/plaques-maroc.git
cd plaques-maroc
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Données : télécharger le dataset « Morocco Car Licence Plate » (version 3,
format YOLOv8) depuis Roboflow Universe et le placer dans `data/images/`
(`train/`, `valid/`, `test/`, `data.yaml`).

Pour l'extension uniquement : installer
[Tesseract-OCR](https://github.com/UB-Mannheim/tesseract/wiki) et placer
`ara.traineddata` et `eng.traineddata` dans `tessdata/` (ou installer la langue
arabe avec Tesseract).

## Utilisation

Toutes les commandes se lancent depuis le dossier `plaques-maroc`.

```bash
# Lire les plaques d'un dossier d'images (par défaut : valid)
python src/lire_plaque.py
python src/lire_plaque.py --dossier data/images/photo_perso --sortie runs/photo_perso

# Entraîner le détecteur
python src/train_yolo.py

# Évaluations
python src/evaluer_localisation.py
python src/evaluer_segmentation.py

# Extension : EasyOCR contre Tesseract
python src/comparer_ocr.py

# Tests unitaires
python -m unittest discover tests
```

`lire_plaque.py` écrit dans le dossier de sortie un `resultats.csv`
(une ligne par image), les images annotées `pred_*` et les zones découpées
`debug_*` (numéro, lettre, code).

## Organisation

```
plaques-maroc/
├── data/
│   ├── images/              dataset Roboflow (non versionné)
│   └── verite_terrain.csv   vérité terrain de 51 images
├── src/
│   ├── train_yolo.py            entraînement YOLOv8n
│   ├── evaluer_localisation.py  taux de localisation
│   ├── redressement.py          estimation de l'angle et rotation
│   ├── segmentation.py          numéro, lettre, code
│   ├── evaluer_segmentation.py  comptages sur les 51 images
│   ├── lire_plaque.py           chaîne complète (EasyOCR)
│   ├── format_plaque.py         format et contrôle de cohérence
│   └── comparer_ocr.py          extension EasyOCR / Tesseract
├── tests/                   tests unitaires
├── notebooks/               essais
├── figures/                 vues de contrôle (redressement, segmentation)
├── rapport/                 checklist et résultats détaillés
└── runs/                    modèles et sorties (non versionné)
```

## Limites

- Plaques standard sur une ligne uniquement ; plaques spéciales exclues.
- Erreurs concentrées sur les images de nuit, floues ou lointaines,
  et sur la lettre arabe.
- Le contrôle rejette les codes régionaux hors de 1 à 89 et les lettres
  absentes de l'alphabet des plaques standard. Il ne valide pas l'affectation
  administrative d'un code ni son statut légal historique; les sources
  publiques utilisées ne sont pas un texte juridique officiel.
- Taux de lecture mesurés sur un petit échantillon (20 et 51 images).

## Sources

- Dataset : chine-jackyie, « Morocco Car Licence Plate », Roboflow Universe,
  CC BY 4.0.
- Références publiques pour la plage des codes régionaux et l'alphabet des
  plaques standard : [Wikipédia (FR)](https://fr.wikipedia.org/wiki/Plaque_d%27immatriculation_marocaine)
  et [Wikipedia (EN)](https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_Morocco);
  elles servent de référence descriptive, pas de validation juridique officielle.
- A. Alahyane et al., « Open data for Moroccan license plates for OCR
  applications », arXiv:2104.08244, 2021.
- Ultralytics YOLO, EasyOCR (JaidedAI), Tesseract OCR, OpenCV.
