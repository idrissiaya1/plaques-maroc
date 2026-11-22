import csv
import os
import re
import cv2
import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


def dessiner_texte_arabe(img_cv2, texte, position, couleur=(0, 255, 0)):
    """Affiche proprement le texte (y compris l'arabe) sur l'image OpenCV via Pillow."""
    img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    draw.text(position, texte, font=font, fill=couleur)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def redresser_plaque(plaque_bgr, angle=-12.0):
    """Applique une légère rotation pour compenser une inclinaison."""
    h, w = plaque_bgr.shape[:2]
    centre = (w // 2, h // 2)
    matrice = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(
        plaque_bgr,
        matrice,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preparer_zone(zone_bgr, scale=3.0):
    """Passe en niveaux de gris, améliore le contraste local et agrandit."""
    gray = cv2.cvtColor(zone_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(gray)
    return cv2.resize(enh, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def lire_zone(reader, zone_img, allowlist):
    """Extrait le texte d'une zone avec une liste de caractères autorisés."""
    res = reader.readtext(zone_img, detail=0, paragraph=True, allowlist=allowlist)
    return "".join(res).strip()


def verifier_coherence(num, lettre, region):
    """Vérification simple de cohérence du format marocain."""
    ok_num = bool(re.fullmatch(r"\d{1,6}", num or ""))
    ok_lettre = bool(re.fullmatch(r"[اأإبتثجحخدذرزسشصضطظعغفقكلمنهويىء]", lettre or ""))
    ok_region = bool(re.fullmatch(r"\d{1,2}", region or ""))
    return ok_num and ok_lettre and ok_region


def main():
    dossier_images = "data/images/valid/images"
    max_images = 20  # Nombre d'images à tester (tu peux augmenter ce chiffre)
    sauvegarder_visuels = True
    dossier_sortie = "runs/ocr_eval"

    if not os.path.exists(dossier_images):
        print(f"Dossier introuvable : {dossier_images}")
        return

    os.makedirs(dossier_sortie, exist_ok=True)
    fichiers = sorted(
        [f for f in os.listdir(dossier_images) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    )[:max_images]

    model = YOLO("runs/detect/plate_model-4/weights/best.pt")
    reader = easyocr.Reader(["ar", "en"], gpu=False)

    chiffres = "0123456789"
    lettres_ar = "اأإبتثجحخدذرزسشصضطظعغفقكلمنهويىء"

    total = len(fichiers)
    nb_detectees = 0
    nb_coherentes = 0
    nb_lettre_ok = 0

    lignes_csv = []

    for idx, nom_fichier in enumerate(fichiers, start=1):
        chemin = os.path.join(dossier_images, nom_fichier)
        img = cv2.imread(chemin)
        if img is None:
            continue

        h_img, w_img, _ = img.shape
        results = model(chemin, verbose=False)

        boxes = results[0].boxes if results else []
        if len(boxes) == 0:
            print(f"[{idx}/{total}] {nom_fichier} -> Aucune plaque détectée")
            lignes_csv.append([nom_fichier, "NON", "", "", "", "", "NON"])
            continue

        nb_detectees += 1
        # On prend la première boîte détectée pour la synthèse par image
        x1, y1, x2, y2 = map(int, boxes[0].xyxy[0])

        pad = 8
        x1_p = max(0, x1 - pad)
        y1_p = max(0, y1 - pad)
        x2_p = min(w_img, x2 + pad)
        y2_p = min(h_img, y2 + pad)

        plaque_crop = img[y1_p:y2_p, x1_p:x2_p]
        plaque_redressee = redresser_plaque(plaque_crop, angle=-12.0)
        _, wp = plaque_redressee.shape[:2]

        # Fenêtre centrale élargie pour mieux capter la lettre arabe
        zone_gauche = preparer_zone(plaque_redressee[:, : int(0.55 * wp)])
        zone_milieu = preparer_zone(plaque_redressee[:, int(0.52 * wp) : int(0.78 * wp)])
        zone_droite = preparer_zone(plaque_redressee[:, int(0.75 * wp) :])

        num = lire_zone(reader, zone_gauche, chiffres)
        lettre = lire_zone(reader, zone_milieu, lettres_ar)
        region = lire_zone(reader, zone_droite, chiffres)

        if lettre in ["ا", "إ", "آ"]:
            lettre = "أ"

        coherente = verifier_coherence(num, lettre, region)
        if coherente:
            nb_coherentes += 1
        if lettre and re.fullmatch(r"[اأإبتثجحخدذرزسشصضطظعغفقكلمنهويىء]", lettre):
            nb_lettre_ok += 1

        formatee = f"{num or '?'} | {lettre or '?'} | {region or '?'}"
        statut_str = "COHÉRENT" if coherente else "À VÉRIFIER"
        print(f"[{idx}/{total}] {nom_fichier} -> {formatee} [{statut_str}]")

        lignes_csv.append(
            [nom_fichier, "OUI", num, lettre, region, formatee, "OUI" if coherente else "NON"]
        )

        if sauvegarder_visuels:
            vis = img.copy()
            # Borner x_texte pour éviter tout dépassement à droite
            x_texte = min(max(5, x1), max(5, w_img - 210))
            y_texte = y1 - 32 if y1 > 38 else min(h_img - 32, y2 + 8)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            vis = dessiner_texte_arabe(vis, formatee, (x_texte, y_texte), couleur=(0, 255, 0))
            cv2.imwrite(os.path.join(dossier_sortie, f"pred_{nom_fichier}"), vis)

    csv_path = os.path.join(dossier_sortie, "resultats_ocr.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Image", "Detectee_YOLO", "Numero", "Lettre", "Region", "Format", "Format_Coherent"])
        writer.writerows(lignes_csv)

    print("\n=== RÉSUMÉ DE L'ÉVALUATION ===")
    print(f"Images analysées        : {total}")
    print(f"Détections YOLO         : {nb_detectees}/{total} ({100 * nb_detectees / max(1, total):.1f} %)")
    print(f"Lettre arabe extraite    : {nb_lettre_ok}/{max(1, nb_detectees)} ({100 * nb_lettre_ok / max(1, nb_detectees):.1f} % des plaques détectées)")
    print(f"Format jugé cohérent    : {nb_coherentes}/{max(1, nb_detectees)} ({100 * nb_coherentes / max(1, nb_detectees):.1f} % des plaques détectées)")
    print(f"CSV et images enregistrés dans : {dossier_sortie}")


if __name__ == "__main__":
    main()
