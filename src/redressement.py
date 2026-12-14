import os
import glob
import math
import cv2
import numpy as np
from ultralytics import YOLO

DOSSIER_IMAGES = "data/images/valid/images"
DOSSIER_SORTIE = "figures/redressement"
NB_IMAGES = 20
ANGLE_MAX = 30            # au-delà, l'estimation est considérée comme fausse
NB_MIN_CARACTERES = 4     # minimum pour tracer une droite fiable
TOLERANCE_HAUTEUR = 0.25  # ±25 % autour de la hauteur dominante


def binariser(plaque_bgr):
    """Caractères sombres -> blanc, avec seuil adaptatif."""
    h = plaque_bgr.shape[0]
    gris = cv2.cvtColor(plaque_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (3, 3), 0)
    bloc = max(11, int(h * 0.6) | 1)  # taille de bloc impaire
    return cv2.adaptiveThreshold(gris, 255,
                                 cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, bloc, 10)


def trouver_caracteres(binaire):
    """Retourne (caractères retenus, tous les candidats).
    Un caractère = contour de forme plausible, avec la hauteur dominante."""
    h = binaire.shape[0]
    contours, _ = cv2.findContours(binaire, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)

    candidats = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if ch < max(12, 0.15 * h) or ch > 0.9 * h:
            continue                      # trop petit ou trop grand
        if not (0.15 * ch <= cw <= 1.0 * ch):
            continue                      # trait fin (|) ou forme trop large
        candidats.append((x, y, cw, ch))

    # Hauteur dominante : celle partagée par le plus de candidats
    retenus = []
    for (_, _, _, h_ref) in candidats:
        groupe = [b for b in candidats
                  if abs(b[3] - h_ref) <= TOLERANCE_HAUTEUR * h_ref]
        if len(groupe) > len(retenus):
            retenus = groupe
    return retenus, candidats


def estimer_angle_lignes(plaque_bgr):
    """Estime l'inclinaison a partir des longs bords quasi horizontaux."""
    largeur = plaque_bgr.shape[1]
    gris = cv2.cvtColor(plaque_bgr, cv2.COLOR_BGR2GRAY)
    bords = cv2.Canny(cv2.GaussianBlur(gris, (3, 3), 0), 50, 150)
    lignes = cv2.HoughLinesP(
        bords,
        1,
        np.pi / 180,
        threshold=max(20, int(largeur * 0.08)),
        minLineLength=max(20, int(largeur * 0.45)),
        maxLineGap=max(5, int(largeur * 0.12)),
    )
    if lignes is None:
        return None

    angles = []
    for x1, y1, x2, y2 in np.asarray(lignes).reshape(-1, 4):
        dx, dy = int(x2 - x1), int(y2 - y1)
        if dx < 0:
            dx, dy = -dx, -dy
        if dx == 0:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        if abs(angle) <= ANGLE_MAX:
            angles.append((angle, math.hypot(dx, dy)))

    if not angles:
        return None

    angles.sort(key=lambda element: element[0])
    poids_total = sum(poids for _, poids in angles)
    cumul = 0.0
    for angle, poids in angles:
        cumul += poids
        if cumul >= poids_total / 2:
            return angle
    return None


def estimer_angle(plaque_bgr):
    """Retourne (angle, retenus, candidats, raison, binaire)."""
    binaire = binariser(plaque_bgr)
    retenus, candidats = trouver_caracteres(binaire)

    if len(retenus) < NB_MIN_CARACTERES:
        angle_lignes = estimer_angle_lignes(plaque_bgr)
        if angle_lignes is None:
            raison = f"seulement {len(retenus)} caractères, angle de ligne introuvable"
            return 0.0, retenus, candidats, raison, binaire
        raison = f"angle estime par lignes ({len(retenus)} caractères)"
        return angle_lignes, retenus, candidats, raison, binaire

    pts = np.array([[x + cw / 2, y + ch / 2] for x, y, cw, ch in retenus],
                   dtype=np.float32)
    vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    if vx < 0:
        vx, vy = -vx, -vy
    angle = math.degrees(math.atan2(vy, vx))

    if abs(angle) > ANGLE_MAX:
        return 0.0, retenus, candidats, f"angle hors limite ({angle:+.1f}°)", binaire
    return angle, retenus, candidats, "ok", binaire


def redresser_plaque(plaque_bgr):
    """Tourne la plaque. Retourne (image, angle, retenus, candidats, raison, binaire)."""
    angle, retenus, candidats, raison, binaire = estimer_angle(plaque_bgr)
    h, w = plaque_bgr.shape[:2]
    matrice = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    droite = cv2.warpAffine(plaque_bgr, matrice, (w, h),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    return droite, angle, retenus, candidats, raison, binaire


def ajuster(im, hauteur):
    """Complète l'image avec du noir en bas pour égaliser les hauteurs."""
    return cv2.copyMakeBorder(im, 0, hauteur - im.shape[0], 0, 0,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def main():
    os.makedirs(DOSSIER_SORTIE, exist_ok=True)
    model = YOLO("runs/detect/plate_model-4/weights/best.pt")
    chemins = sorted(glob.glob(os.path.join(DOSSIER_IMAGES, "*.jpg")))

    n = 0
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
        plaque = img[max(0, y1 - pad):min(h_img, y2 + pad),
                     max(0, x1 - pad):min(w_img, x2 + pad)]

        droite, angle, retenus, candidats, raison, binaire = redresser_plaque(plaque)
        print(f"{n:02d}  taille {plaque.shape[1]}x{plaque.shape[0]} | "
              f"angle {angle:+.1f}° | {len(retenus)} retenus "
              f"({len(candidats)} candidats) | {raison}")

        # Vue du milieu : rouge = candidats, vert = caractères retenus
        vue = cv2.cvtColor(binaire, cv2.COLOR_GRAY2BGR)
        for (x, y, cw, ch) in candidats:
            cv2.rectangle(vue, (x, y), (x + cw, y + ch), (0, 0, 255), 1)
        for (x, y, cw, ch) in retenus:
            cv2.rectangle(vue, (x, y), (x + cw, y + ch), (0, 255, 0), 1)

        hh = max(plaque.shape[0], droite.shape[0])
        trio = np.hstack([ajuster(plaque, hh), ajuster(vue, hh), ajuster(droite, hh)])
        cv2.imwrite(os.path.join(DOSSIER_SORTIE, f"plaque_{n:02d}.png"), trio)
        n += 1

    print(f"{n} plaques traitées, résultats dans {DOSSIER_SORTIE}")


if __name__ == "__main__":
    main()