import cv2
import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

CHIFFRES = "0123456789"
LETTRES_PLAQUE = "أبجدهوطش"  # à vérifier avec ton cours / dataset


def dessiner_texte_arabe(img_cv2, texte, position, couleur=(0, 255, 0)):
    img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    draw.text(position, texte, font=font, fill=couleur)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def redresser_plaque(plaque_bgr, angle=-12.0):
    h, w = plaque_bgr.shape[:2]
    matrice = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(plaque_bgr, matrice, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def preparer_zone(zone_bgr, scale=3.0, bord=0):
    """Gris + contraste + agrandissement (+ bord blanc optionnel)."""
    gray = cv2.cvtColor(zone_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(gray)
    enh = cv2.resize(enh, (0, 0), fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC)
    if bord > 0:
        enh = cv2.copyMakeBorder(enh, bord, bord, bord, bord,
                                 cv2.BORDER_CONSTANT, value=255)
    return enh


def lire_chiffres(reader, zone_img):
    """Chiffres : readtext (détection + lecture), comme avant."""
    res = reader.readtext(zone_img, detail=0, paragraph=True,
                          allowlist=CHIFFRES)
    return "".join(res).strip()


def lire_lettre(reader, zone_img):
    """Lettre arabe : recognize (lecture directe, sans détection)."""
    res = reader.recognize(zone_img, allowlist=LETTRES_PLAQUE, detail=1)
    if not res:
        return ""
    return res[0][1].strip()


def main():
    model = YOLO("runs/detect/plate_model-4/weights/best.pt")
    reader_en = easyocr.Reader(["en"], gpu=False)  # chiffres
    reader_ar = easyocr.Reader(["ar"], gpu=False)  # lettre

    image_path = "data/images/valid/images/IMG-20200725-WA0000_jpg.rf.91c47c76ef5d112a3fdc63f9ea2a322e.jpg"
    img = cv2.imread(image_path)
    if img is None:
        print("Erreur : image introuvable.")
        return

    h_img, w_img, _ = img.shape
    results = model(image_path)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            pad = 8
            x1_p, y1_p = max(0, x1 - pad), max(0, y1 - pad)
            x2_p, y2_p = min(w_img, x2 + pad), min(h_img, y2 + pad)

            plaque = redresser_plaque(img[y1_p:y2_p, x1_p:x2_p], angle=-12.0)
            wp = plaque.shape[1]

            zone_gauche = preparer_zone(plaque[:, : int(0.56 * wp)])
            zone_milieu = preparer_zone(plaque[:, int(0.54 * wp): int(0.76 * wp)],
                                        scale=4.0, bord=20)
            zone_droite = preparer_zone(plaque[:, int(0.74 * wp):])

            # Images de contrôle
            cv2.imwrite("debug_gauche.png", zone_gauche)
            cv2.imwrite("debug_milieu.png", zone_milieu)
            cv2.imwrite("debug_droite.png", zone_droite)

            num = lire_chiffres(reader_en, zone_gauche)
            lettre = lire_lettre(reader_ar, zone_milieu)
            region = lire_chiffres(reader_en, zone_droite)

            if lettre in ["ا", "إ", "آ"]:
                lettre = "أ"

            resultat = f"{num or '?'} | {lettre or '?'} | {region or '?'}"
            print(f">>> FORMAT OFFICIEL : {resultat}")

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            img = dessiner_texte_arabe(img, resultat, (x1, max(0, y1 - 35)))

    cv2.imshow("Lecture Plaque Marocaine", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()