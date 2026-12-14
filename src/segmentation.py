import glob
import os

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from src.redressement import binariser, redresser_plaque, trouver_caracteres
except ImportError:
    from redressement import binariser, redresser_plaque, trouver_caracteres

DOSSIER_IMAGES = "data/images/valid/images"
DOSSIER_SORTIE = "figures/segmentation"
DOSSIER_LETTRES = "figures/segmentation/lettres"
NB_IMAGES = 20
LARGEUR_MIN = 0.12
LARGEUR_MAX = 1.35


def ecart(a, b):
    """Espace horizontal entre la boîte a et la boîte b (à sa droite)."""
    return b[0] - (a[0] + a[2])


def trouver_chiffres(plaque):
    """Boîtes (x, y, w, h) des chiffres, triées de gauche à droite."""
    hauteur, largeur = plaque.shape[:2]
    gris = cv2.cvtColor(plaque, cv2.COLOR_BGR2GRAY)
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    gris = cv2.GaussianBlur(gris, (3, 3), 0)

    _, otsu = cv2.threshold(
        gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    bloc = max(11, min(31, int(hauteur * 0.45) | 1))
    adaptatif = cv2.adaptiveThreshold(
        gris,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bloc,
        9,
    )

    meilleures_boites = []
    meilleur_score = float("-inf")
    for masque in (otsu, adaptatif, binariser(plaque)):
        contours, _ = cv2.findContours(
            masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidats = []
        aire_min = max(3, 0.003 * hauteur * hauteur)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h < max(8, 0.20 * hauteur) or h > 0.92 * hauteur:
                continue
            if w < max(3, LARGEUR_MIN * h) or w > LARGEUR_MAX * h:
                continue
            if cv2.contourArea(contour) < aire_min:
                continue
            if w > 0.30 * largeur:
                continue
            candidats.append((x, y, w, h))

        for reference in candidats:
            groupe = [
                boite
                for boite in candidats
                if abs(boite[3] - reference[3]) <= 0.30 * reference[3]
            ]
            if len(groupe) < 3:
                continue

            centre_y = float(np.median([y + h / 2 for _, y, _, h in groupe]))
            groupe = [
                boite
                for boite in groupe
                if abs(boite[1] + boite[3] / 2 - centre_y)
                <= 0.30 * reference[3]
            ]
            if len(groupe) < 3:
                continue

            hauteurs = np.array([h for _, _, _, h in groupe], dtype=float)
            centres_y = np.array(
                [y + h / 2 for _, y, _, h in groupe], dtype=float
            )
            score = (
                len(groupe)
                - np.std(hauteurs) / max(np.mean(hauteurs), 1)
                - np.std(centres_y) / max(np.mean(hauteurs), 1)
            )
            if score > meilleur_score:
                meilleur_score = score
                meilleures_boites = groupe

    if len(meilleures_boites) < 5:
        retenus, _ = trouver_caracteres(binariser(plaque))
        if retenus:
            hauteur_mediane = float(np.median([boite[3] for boite in retenus]))
            centre_y = float(
                np.median([y + h / 2 for _, y, _, h in retenus])
            )
            retenus = [
                boite
                for boite in retenus
                if abs(boite[3] - hauteur_mediane) <= 0.30 * hauteur_mediane
                and abs(boite[1] + boite[3] / 2 - centre_y)
                <= 0.35 * hauteur_mediane
            ]
        fallback = []
        for boite in sorted(retenus, key=lambda item: item[0]):
            centre = boite[0] + boite[2] / 2
            if fallback and centre <= fallback[-1][0] + fallback[-1][2]:
                continue
            fallback.append(boite)
        if len(fallback) > len(meilleures_boites):
            meilleures_boites = fallback

    return sorted(meilleures_boites, key=lambda boite: boite[0])


def trouver_chiffres_bande(plaque):
    """Cherche les caractères dans la bande horizontale la plus détaillée."""
    hauteur = plaque.shape[0]
    gris = cv2.cvtColor(plaque, cv2.COLOR_BGR2GRAY)
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    gris = cv2.GaussianBlur(gris, (3, 3), 0)

    gradient = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3)
    energie = np.mean(np.abs(gradient), axis=1)
    hauteur_fenetre = max(10, int(hauteur * 0.30))
    energie_lissee = np.convolve(
        energie,
        np.ones(hauteur_fenetre) / hauteur_fenetre,
        mode="valid",
    )
    debut = int(np.argmax(energie_lissee))
    haut = max(0, debut - 2)
    bas = min(hauteur, debut + hauteur_fenetre + 2)
    bande = gris[haut:bas, :]
    hauteur_bande = bande.shape[0]

    _, otsu = cv2.threshold(
        bande, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    bloc = max(11, min(31, int(hauteur_bande * 0.70) | 1))
    adaptatif = cv2.adaptiveThreshold(
        bande,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bloc,
        7,
    )

    meilleur = None
    meilleur_score = None
    for masque in (otsu, adaptatif):
        for retrieval in (cv2.RETR_EXTERNAL, cv2.RETR_LIST):
            contours, _ = cv2.findContours(
                masque, retrieval, cv2.CHAIN_APPROX_SIMPLE
            )
            candidats = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if h < max(6, 0.30 * hauteur_bande) or h > 0.98 * hauteur_bande:
                    continue
                if w < max(2, 0.25 * h) or w > 1.45 * h:
                    continue
                if cv2.contourArea(contour) < 2:
                    continue
                candidats.append((x, y + haut, w, h))

            candidats = sorted(set(candidats), key=lambda boite: boite[0])
            candidats_sans_interieurs = []
            for boite in candidats:
                x, y, w, h = boite
                aire = w * h
                est_interieur = any(
                    autre != boite
                    and autre[2] * autre[3] > 1.2 * aire
                    and max(
                        0,
                        min(x + w, autre[0] + autre[2]) - max(x, autre[0]),
                    )
                    * max(
                        0,
                        min(y + h, autre[1] + autre[3]) - max(y, autre[1]),
                    )
                    >= 0.75 * aire
                    for autre in candidats
                )
                if not est_interieur:
                    candidats_sans_interieurs.append(boite)
            candidats = candidats_sans_interieurs

            zones = separer_zones(
                candidats,
                largeur_min_lettre=1.5,
                preferer_code_double=True,
            )
            if zones is None:
                continue

            numero, _, code = zones
            groupes = numero + code
            chevauchement = 0.0
            for index, boite_a in enumerate(groupes):
                ax, ay, aw, ah = boite_a
                for bx, by, bw, bh in groupes[index + 1 :]:
                    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx))
                    intersection *= max(0, min(ay + ah, by + bh) - max(ay, by))
                    aire_min = min(aw * ah, bw * bh)
                    if aire_min:
                        chevauchement += intersection / aire_min

            score = (
                len(code),
                -chevauchement,
                len(numero),
                code[0][0] / plaque.shape[1],
                -len(candidats),
            )
            if meilleur_score is None or score > meilleur_score:
                meilleur = (candidats, zones)
                meilleur_score = score

    return meilleur


def separer_zones(
    boites, largeur_min_lettre=2.0, preferer_code_double=False
):
    """Numéro de 4-5 chiffres | lettre | code de 1-2 chiffres."""
    if len(boites) < 5:
        return None

    candidats = []
    for nb_numero in (4, 5):
        for nb_code in (1, 2):
            if nb_numero + nb_code > len(boites):
                continue

            numero = boites[:nb_numero]
            code = boites[-nb_code:]
            x1 = numero[-1][0] + numero[-1][2]
            x2 = code[0][0]
            if x2 <= x1:
                continue

            hauteur_mediane = float(
                np.median([boite[3] for boite in numero + code])
            )
            largeur_lettre = x2 - x1
            if largeur_lettre < largeur_min_lettre * hauteur_mediane:
                continue

            score = abs(largeur_lettre / hauteur_mediane - 3.0) * 0.1
            for groupe in (numero, code):
                ecarts = [
                    ecart(groupe[i], groupe[i + 1]) / hauteur_mediane
                    for i in range(len(groupe) - 1)
                ]
                score += sum(max(0.0, espace - 0.65) for espace in ecarts)
                if len(ecarts) > 1:
                    score += float(np.std(ecarts))
                for i, boite in enumerate(groupe):
                    if boite[2] / max(boite[3], 1) >= 0.5:
                        continue
                    voisins = []
                    if i > 0:
                        voisins.append(ecarts[i - 1])
                    if i < len(ecarts):
                        voisins.append(ecarts[i])
                    if any(espace > 0.45 for espace in voisins):
                        score += 1.0

            score += abs(nb_numero - 5) * 0.1
            code_reference = 2 if preferer_code_double else 1.5
            score += abs(nb_code - code_reference) * 0.05
            candidats.append((score, numero, (x1, x2), code))

    if not candidats:
        return None

    _, numero, x_lettre, code = min(candidats, key=lambda candidat: candidat[0])
    return numero, x_lettre, code


def bande_texte(boites, hauteur_image):
    """Hauteurs (haut, bas) de la ligne de chiffres."""
    haut = int(np.median([y for _, y, _, _ in boites]))
    bas = int(np.median([y + h for _, y, _, h in boites]))
    return max(0, haut - 2), min(hauteur_image, bas + 2)


def projeter_boites(boites, binaire, bande):
    """Resserre chaque candidat sur ses colonnes actives par projection."""
    haut, bas = bande
    if bas <= haut:
        return None
    _, largeur = binaire.shape
    seuil = max(1, int(round((bas - haut) * 0.02)))
    segments = []

    for x, _, w, _ in boites:
        debut = max(0, x)
        fin = min(largeur, x + w)
        projection = np.count_nonzero(binaire[haut:bas, debut:fin], axis=0)
        colonnes = np.flatnonzero(projection >= seuil)
        if colonnes.size == 0:
            return None
        x1 = debut + int(colonnes[0])
        x2 = debut + int(colonnes[-1])
        if x2 < x1:
            return None
        segments.append([x1, x2])

    return segments


def _trouver_coupure(
    segments,
    binaire,
    bande,
    nombre_attendu,
    etendue_max,
    largeur_min,
    vallee_max,
    equilibre_min,
):
    """Cherche une vallée verticale fiable dans un segment probablement fusionné."""
    if len(segments) != nombre_attendu:
        return None

    haut, bas = bande
    hauteur = bas - haut
    etendue = max(fin for _, fin in segments) - min(debut for debut, _ in segments) + 1
    if hauteur <= 0 or etendue / hauteur > etendue_max:
        return None

    meilleure_coupure = None
    for index, (debut, fin) in enumerate(segments):
        largeur = fin - debut + 1
        if largeur < largeur_min * hauteur:
            continue

        projection = np.count_nonzero(
            binaire[haut:bas, debut : fin + 1], axis=0
        ).astype(float)
        lissee = np.convolve(projection, np.ones(3) / 3, mode="same")
        pic = float(np.max(lissee))
        if pic <= 0:
            continue

        debut_recherche = max(2, int(0.20 * largeur))
        fin_recherche = min(largeur - 2, int(0.80 * largeur))
        for position in range(debut_recherche, fin_recherche + 1):
            if min(position, largeur - position) < 0.30 * hauteur:
                continue
            if (
                lissee[position] > lissee[position - 1]
                or lissee[position] > lissee[position + 1]
            ):
                continue

            pic_gauche = float(np.max(lissee[:position]))
            pic_droit = float(np.max(lissee[position + 1 :]))
            pic_secondaire = min(pic_gauche, pic_droit)
            if pic_secondaire <= 0:
                continue

            ratio_vallee = lissee[position] / pic_secondaire
            equilibre = pic_secondaire / pic
            if ratio_vallee > vallee_max or equilibre < equilibre_min:
                continue

            candidat = (ratio_vallee, -equilibre, index, position)
            if meilleure_coupure is None or candidat < meilleure_coupure:
                meilleure_coupure = candidat

    if meilleure_coupure is None:
        return None

    _, _, index, position = meilleure_coupure
    debut, fin = segments[index]
    coupure = debut + position
    return (
        segments[:index]
        + [[debut, coupure], [coupure + 1, fin]]
        + segments[index + 1 :]
    )


def _trouver_segment_manquant(segments, binaire, bande):
    """Repère un glyphe actif dans un grand intervalle entre deux candidats."""
    if len(segments) != 4:
        return None

    haut, bas = bande
    hauteur = bas - haut
    if hauteur <= 0:
        return None

    meilleur = None
    seuil = max(1, int(round(0.10 * hauteur)))
    for index in range(len(segments) - 1):
        debut = segments[index][1] + 1
        fin = segments[index + 1][0] - 1
        largeur_intervalle = fin - debut + 1
        if largeur_intervalle < 0.35 * hauteur:
            continue

        projection = np.count_nonzero(
            binaire[haut:bas, debut : fin + 1], axis=0
        )
        colonnes = np.flatnonzero(projection >= seuil)
        if colonnes.size == 0:
            continue

        groupes = []
        debut_groupe = precedent = int(colonnes[0])
        for colonne in colonnes[1:]:
            colonne = int(colonne)
            if colonne - precedent > 2:
                groupes.append((debut_groupe, precedent))
                debut_groupe = colonne
            precedent = colonne
        groupes.append((debut_groupe, precedent))

        for debut_groupe, fin_groupe in groupes:
            largeur = fin_groupe - debut_groupe + 1
            if not 0.30 * hauteur <= largeur <= 1.20 * hauteur:
                continue

            score = (largeur, largeur_intervalle, -index)
            if meilleur is None or score > meilleur[0]:
                meilleur = (
                    score,
                    [debut + debut_groupe, debut + fin_groupe],
                )

    return meilleur[1] if meilleur is not None else None


def _normaliser_segments(segments):
    """Supprime les chevauchements sans inverser l'ordre des caractères."""
    resultat = sorted([segment[:] for segment in segments], key=lambda item: item[0])
    for index in range(len(resultat) - 1):
        debut, fin = resultat[index]
        debut_suivant, fin_suivant = resultat[index + 1]
        if fin < debut_suivant:
            continue

        centre = (debut + fin) / 2
        centre_suivant = (debut_suivant + fin_suivant) / 2
        if centre >= centre_suivant:
            continue

        frontiere = int((centre + centre_suivant) / 2)
        if not debut <= frontiere < fin_suivant:
            continue

        resultat[index][1] = min(fin, frontiere)
        resultat[index + 1][0] = max(debut_suivant, frontiere + 1)

    return resultat


def corriger_groupes_projection(numero, code, binaire, bande):
    """Corrige une fusion nette ou un candidat manquant dans les groupes."""
    numero_corrige = _trouver_coupure(
        numero,
        binaire,
        bande,
        nombre_attendu=4,
        etendue_max=4.5,
        largeur_min=0.75,
        vallee_max=0.50,
        equilibre_min=0.60,
    )
    if numero_corrige is None:
        segment_manquant = _trouver_segment_manquant(numero, binaire, bande)
        numero_corrige = (
            sorted(numero + [segment_manquant], key=lambda segment: segment[0])
            if segment_manquant is not None
            else numero
        )

    code_corrige = _trouver_coupure(
        code,
        binaire,
        bande,
        nombre_attendu=1,
        etendue_max=1.5,
        largeur_min=0.50,
        vallee_max=0.20,
        equilibre_min=0.40,
    )
    return (
        _normaliser_segments(numero_corrige),
        _normaliser_segments(code_corrige if code_corrige is not None else code),
    )


def _filtrer_petits_candidats(boites):
    """Retire les petits composants de bruit avant de chercher un code double."""
    if not boites:
        return []
    hauteurs = sorted((boite[3] for boite in boites), reverse=True)
    hauteur_reference = float(np.median(hauteurs[:5]))
    return [
        boite for boite in boites
        if boite[3] >= 0.58 * hauteur_reference
    ]


def _code_double_coherent(code):
    if len(code) != 2:
        return False
    gauche, droite = sorted(code, key=lambda boite: boite[0])
    hauteur = float(np.median((gauche[3], droite[3])))
    if hauteur <= 0:
        return False

    ecart_horizontal = droite[0] - (gauche[0] + gauche[2])
    rapport_largeur = min(gauche[2], droite[2]) / max(gauche[2], droite[2])
    rapport_hauteur = min(gauche[3], droite[3]) / max(gauche[3], droite[3])
    ecart_vertical = abs(
        (gauche[1] + gauche[3] / 2) - (droite[1] + droite[3] / 2)
    )
    espacement_coherent = (
        0.03 * hauteur <= ecart_horizontal <= 1.1 * hauteur
        or (
            -0.02 * hauteur <= ecart_horizontal <= 0.02 * hauteur
            and rapport_largeur >= 0.75
        )
    )
    return (
        espacement_coherent
        and rapport_largeur >= 0.50
        and rapport_hauteur >= 0.65
        and ecart_vertical <= 0.25 * hauteur
    )


def _projection_numero_avant_lettre(plaque, numero, x_lettre, bande):
    if len(numero) != 4:
        return None

    haut, bas = bande
    hauteur_bande = bas - haut
    if hauteur_bande <= 0:
        return None

    debut = numero[-1][0] + numero[-1][2]
    fin = min(
        x_lettre[1],
        int(debut + 1.3 * hauteur_bande),
        plaque.shape[1],
    )
    if fin <= debut:
        return None

    projection = np.count_nonzero(
        binariser(plaque)[haut:bas, debut:fin], axis=0
    )
    colonnes_actives = np.flatnonzero(
        projection >= 0.25 * hauteur_bande
    )
    segments = []
    if colonnes_actives.size:
        debut_segment = precedent = int(colonnes_actives[0])
        for colonne in colonnes_actives[1:]:
            colonne = int(colonne)
            if colonne - precedent > 2:
                segments.append((debut + debut_segment, debut + precedent))
                debut_segment = colonne
            precedent = colonne
        segments.append((debut + debut_segment, debut + precedent))

    candidats = [
        (x1, x2)
        for x1, x2 in segments
        if 0.35 * hauteur_bande <= x2 - x1 + 1 <= hauteur_bande
    ]
    if len(candidats) < 2:
        return None

    premier, second = candidats[:2]
    largeur = premier[1] - premier[0] + 1
    ecart = second[0] - premier[1] - 1
    if (
        premier[0] - debut > 0.15 * hauteur_bande
        or ecart < 0.08 * hauteur_bande
    ):
        return None

    boite = (premier[0], haut, largeur, hauteur_bande)
    return boite, (premier[1] + 1, x_lettre[1])


def _projection_code_double(plaque, x_lettre, code, bande, boites_bande):
    haut, bas = bande
    hauteur_bande = bas - haut
    if hauteur_bande <= 0 or len(code) != 1:
        return None

    binaire = binariser(plaque)
    debut = max(0, int(x_lettre[1] - 0.75 * hauteur_bande))
    fin = min(binaire.shape[1], int(0.96 * binaire.shape[1]))
    if fin <= debut:
        return None

    projection = np.count_nonzero(binaire[haut:bas, debut:fin], axis=0)
    seuil_projection = 0.25 if not boites_bande else 0.20
    colonnes_actives = np.flatnonzero(
        projection >= seuil_projection * hauteur_bande
    )
    segments = []
    if colonnes_actives.size:
        debut_segment = precedent = int(colonnes_actives[0])
        for colonne in colonnes_actives[1:]:
            colonne = int(colonne)
            if colonne - precedent > 2:
                segments.append((debut + debut_segment, debut + precedent))
                debut_segment = colonne
            precedent = colonne
        segments.append((debut + debut_segment, debut + precedent))

    candidats = [
        (x1, haut, x2 - x1 + 1, hauteur_bande)
        for x1, x2 in segments
        if 0.25 * hauteur_bande <= x2 - x1 + 1 <= 1.35 * hauteur_bande
    ]
    if len(candidats) < 2:
        return None

    paire = candidats[-2:]
    largeurs = [boite[2] for boite in paire]
    largeur_minimum_maximale = (
        0.30 * hauteur_bande
        if not boites_bande and code[0][2] < 0.80 * hauteur_bande
        else 0.50 * hauteur_bande
    )
    if (
        max(largeurs) < largeur_minimum_maximale
        or min(largeurs) < 0.25 * hauteur_bande
        or not _code_double_coherent(paire)
    ):
        return None

    boite_code = code[0]
    if boite_code[2] >= 0.80 * hauteur_bande:
        marge = 0.35 * hauteur_bande
        ancree = (
            paire[0][0] >= boite_code[0] - marge
            and paire[1][0] + paire[1][2]
            <= boite_code[0] + boite_code[2] + marge
        )
    else:
        def chevauche(boite, candidate):
            return (
                boite[0] < candidate[0] + candidate[2]
                and boite[0] + boite[2] > candidate[0]
            )

        ancree_droite = any(
            chevauche(boite, paire[-1]) for boite in boites_bande
        )
        ecart_horizontal = paire[1][0] - (
            paire[0][0] + paire[0][2]
        )
        ancree_gauche_forte = (
            min(largeurs) >= 0.65 * hauteur_bande
            and ecart_horizontal <= 0.20 * hauteur_bande
            and any(chevauche(boite, paire[0]) for boite in boites_bande)
        )
        ancree_code = any(chevauche(boite, paire[-1]) for boite in code)
        ancree = ancree_droite or ancree_gauche_forte or ancree_code
    return paire if ancree else None


def _alternative_code_double(plaque, numero, x_lettre, code):
    resultat_bande = trouver_chiffres_bande(plaque)
    boites = _filtrer_petits_candidats(
        resultat_bande[0] if resultat_bande is not None else []
    )
    if boites:
        zones = separer_zones(
            boites,
            largeur_min_lettre=1.5,
            preferer_code_double=True,
        )
        if zones is not None:
            numero_alt, _, code_alt = zones
            meme_nombre = len(numero_alt) == len(numero)
            nombre_corrige = len(numero) == 4 and len(numero_alt) == 5
            if (
                _code_double_coherent(code_alt)
                and (meme_nombre or nombre_corrige)
            ):
                return zones

    hauteurs = sorted((boite[3] for boite in boites), reverse=True)
    if hauteurs:
        hauteur_reference = float(np.median(hauteurs[:5]))
        debut_code = x_lettre[1] - 0.75 * hauteur_reference
        candidats_code = sorted(
            (
                boite
                for boite in boites
                if debut_code <= boite[0] < 0.96 * plaque.shape[1]
                and boite[3] >= 0.58 * hauteur_reference
            ),
            key=lambda boite: boite[0],
        )
        code_alt = candidats_code[-2:]
        if len(code_alt) == 2 and _code_double_coherent(code_alt):
            return numero, (x_lettre[0], code_alt[0][0]), code_alt

    bande = bande_texte(numero + code, plaque.shape[0])
    code_projection = _projection_code_double(
        plaque, x_lettre, code, bande, boites
    )
    if code_projection is None:
        return None
    return numero, (x_lettre[0], code_projection[0][0]), code_projection


def segmenter(plaque):
    """Retourne ((numero, x_lettre, code, bande), raison)."""
    boites = trouver_chiffres(plaque)
    zones = separer_zones(boites)
    solution_secours = False
    if zones is None:
        solution_bande = trouver_chiffres_bande(plaque)
        if solution_bande is not None:
            boites, zones = solution_bande
            solution_secours = True
    if zones is not None and len(zones[2]) == 1:
        zones_alternatives = _alternative_code_double(
            plaque, zones[0], zones[1], zones[2]
        )
        if zones_alternatives is not None:
            zones = zones_alternatives
    if zones is None:
        return None, f"format introuvable ({len(boites)} boîtes candidates)"
    numero, x_lettre, code = zones
    if solution_secours and len(code) == 1:
        x, y, w, h = code[0]
        limite_droite = int(plaque.shape[1] * 0.96)
        if x + w < limite_droite:
            code = [(x, y, limite_droite - x, h)]
    if solution_secours:
        bande = bande_texte(numero + code, plaque.shape[0])
        binaire = binariser(plaque)
        numero_projete = projeter_boites(numero, binaire, bande)
        code_projete = projeter_boites(code, binaire, bande)
        if numero_projete is not None and code_projete is not None:
            numero_projete, code_projete = corriger_groupes_projection(
                numero_projete, code_projete, binaire, bande
            )
            if (
                4 <= len(numero_projete) <= 5
                and 1 <= len(code_projete) <= 2
            ):
                haut, bas = bande
                hauteur_bande = bas - haut
                numero = [
                    (x1, haut, x2 - x1 + 1, hauteur_bande)
                    for x1, x2 in numero_projete
                ]
                code = [
                    (x1, haut, x2 - x1 + 1, hauteur_bande)
                    for x1, x2 in code_projete
                ]
    if not solution_secours:
        bande = bande_texte(numero + code, plaque.shape[0])
        if len(numero) == 4:
            segments = [
                [x, x + largeur - 1]
                for x, _, largeur, _ in numero
            ]
            segment_manquant = _trouver_segment_manquant(
                segments, binariser(plaque), bande
            )
            if segment_manquant is not None:
                x1, x2 = segment_manquant
                haut, bas = bande
                numero = sorted(
                    numero + [(x1, haut, x2 - x1 + 1, bas - haut)],
                    key=lambda boite: boite[0],
                )
    if len(numero) == 4:
        chiffre_avant_lettre = _projection_numero_avant_lettre(
            plaque, numero, x_lettre, bande
        )
        if chiffre_avant_lettre is not None:
            boite, x_lettre = chiffre_avant_lettre
            numero = sorted(numero + [boite], key=lambda item: item[0])
    raison = "bande de secours" if solution_secours else "ok"
    return (numero, x_lettre, code, bande), raison


def trouver_lettre(plaque, x_lettre, bande, secours=False):
    """Isole le composant de lettre le plus proche du centre de son intervalle."""
    hauteur, largeur = plaque.shape[:2]
    xl1, xl2 = x_lettre
    haut, bas = bande
    xl1, xl2 = max(0, xl1), min(largeur, xl2)
    haut, bas = max(0, haut), min(hauteur, bas)

    if xl2 - xl1 >= 5 and bas - haut >= 10:
        masque = binariser(plaque)[haut:bas, xl1:xl2].copy()
        secours_actif = secours or xl2 - xl1 > 0.35 * largeur
        if secours_actif:
            lignes_bord = np.count_nonzero(masque, axis=1) > 0.70 * (xl2 - xl1)
            masque[lignes_bord, :] = 0
        projection = np.count_nonzero(masque, axis=0)
        seuil = max(1, int(round(0.12 * (bas - haut))))
        colonnes = np.flatnonzero(projection >= seuil)
        groupes = []
        if colonnes.size:
            debut = precedent = int(colonnes[0])
            for colonne in colonnes[1:]:
                colonne = int(colonne)
                if colonne - precedent > 2:
                    groupes.append((debut, precedent))
                    debut = colonne
                precedent = colonne
            groupes.append((debut, precedent))

        if groupes:
            centre_intervalle = (xl1 + xl2) / 2
            if secours_actif:
                groupes = [
                    groupe
                    for groupe in groupes
                    if 0.30 * (bas - haut)
                    <= groupe[1] - groupe[0] + 1
                    <= 3.0 * (bas - haut)
                ]
                if groupes:
                    debut, fin = min(
                        groupes,
                        key=lambda groupe: abs(
                            xl1
                            + (groupe[0] + groupe[1] + 1) / 2
                            - centre_intervalle
                        ),
                    )
                    marge = max(2, int(0.10 * (bas - haut)))
                    x1 = max(xl1, xl1 + debut - marge)
                    x2 = min(xl2, xl1 + fin + 1 + marge)
                    y1, y2 = max(0, haut - 2), min(hauteur, bas + 2)
                    return x1, y1, x2 - x1, y2 - y1
            else:
                debut, fin = min(
                    groupes,
                    key=lambda groupe: abs(
                        xl1 + (groupe[0] + groupe[1] + 1) / 2
                        - centre_intervalle
                    ),
                )
                x1 = xl1 + debut
                x2 = xl1 + fin + 1
                if x2 - x1 <= 2.6 * (bas - haut):
                    marge = max(2, int(0.10 * (bas - haut)))
                    x1 = max(xl1, x1 - marge)
                    x2 = min(xl2, x2 + marge)
                    y1, y2 = max(0, haut - 2), min(hauteur, bas + 2)
                    return x1, y1, x2 - x1, y2 - y1

    if secours or xl2 - xl1 > 0.35 * largeur:
        x1, x2 = int(0.62 * largeur), int(0.74 * largeur)
        y1, y2 = int(0.12 * hauteur), int(0.85 * hauteur)
        return x1, y1, x2 - x1, y2 - y1

    if xl2 - xl1 < 5 or bas - haut < 10:
        return None
    marge_x = max(2, int(0.12 * (xl2 - xl1)))
    if xl2 - xl1 - 2 * marge_x >= 10:
        xl1 += marge_x
        xl2 -= marge_x
    largeur_lettre = min(xl2 - xl1, max(18, int(0.20 * largeur)))
    centre = (xl1 + xl2) // 2
    x1 = max(xl1, centre - largeur_lettre // 2)
    x2 = min(xl2, x1 + largeur_lettre)
    y1, y2 = max(0, haut - 2), min(hauteur, bas + 2)
    return x1, y1, x2 - x1, y2 - y1


def decouper(plaque, boite, marge=3):
    """Image couleur de la boîte, avec une petite marge."""
    x, y, w, h = boite
    return plaque[
        max(0, y - marge) : y + h + marge,
        max(0, x - marge) : x + w + marge,
    ]


def dessiner(plaque, resultat, lettre):
    """bleu = numéro, rouge = lettre, vert = code, jaune = zone lettre."""
    vue = plaque.copy()
    if resultat is not None:
        numero, (xl1, xl2), code, (haut, bas) = resultat
        for x, y, w, h in numero:
            cv2.rectangle(vue, (x, y), (x + w, y + h), (255, 0, 0), 1)
        for x, y, w, h in code:
            cv2.rectangle(vue, (x, y), (x + w, y + h), (0, 200, 0), 1)
        if lettre is None:
            cv2.rectangle(vue, (xl1, haut), (xl2, bas), (0, 255, 255), 1)
    if lettre is not None:
        x, y, w, h = lettre
        cv2.rectangle(vue, (x, y), (x + w, y + h), (0, 0, 255), 1)
    return cv2.resize(vue, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def montage(lettres, h=60, w=140, colonnes=5):
    """Grille de toutes les lettres découpées : [(numéro, image ou None), ...]."""
    cases = []
    for n, crop in lettres:
        case = np.zeros((h + 16, w, 3), np.uint8)
        cv2.putText(
            case, f"{n:02d}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1
        )
        if crop is None or crop.size == 0:
            cv2.putText(
                case, "aucune", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
            )
        else:
            f = min(h / crop.shape[0], w / crop.shape[1])
            c = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            case[16 : 16 + c.shape[0], : c.shape[1]] = c
        cases.append(case)
    while len(cases) % colonnes:
        cases.append(np.zeros_like(cases[0]))
    lignes = [np.hstack(cases[i : i + colonnes]) for i in range(0, len(cases), colonnes)]
    return np.vstack(lignes)


def main():
    os.makedirs(DOSSIER_SORTIE, exist_ok=True)
    os.makedirs(DOSSIER_LETTRES, exist_ok=True)
    model = YOLO("runs/detect/plate_model-4/weights/best.pt")
    chemins = sorted(glob.glob(os.path.join(DOSSIER_IMAGES, "*.jpg")))

    lettres = []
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
        plaque = img[
            max(0, y1 - pad) : min(h_img, y2 + pad),
            max(0, x1 - pad) : min(w_img, x2 + pad),
        ]

        droite = redresser_plaque(plaque)[0]
        resultat, raison = segmenter(droite)

        lettre, crop = None, None
        if resultat is None:
            print(f"{n:02d}  échec : {raison}")
        else:
            numero, x_lettre, code, bande = resultat
            lettre = trouver_lettre(
                droite, x_lettre, bande, secours=raison != "ok"
            )
            if lettre is not None:
                crop = decouper(droite, lettre, marge=0)
                cv2.imwrite(
                    os.path.join(DOSSIER_LETTRES, f"lettre_{n:02d}.png"), crop
                )
            texte = (
                f"lettre {lettre[2]}x{lettre[3]} px"
                if lettre is not None
                else "lettre INTROUVABLE"
            )
            suffixe = " [bande de secours]" if raison != "ok" else ""
            print(
                f"{n:02d}  numéro {len(numero)} | {texte} | "
                f"code {len(code)}{suffixe}"
            )

        lettres.append((n, crop))
        cv2.imwrite(
            os.path.join(DOSSIER_SORTIE, f"plaque_{n:02d}.png"),
            dessiner(droite, resultat, lettre),
        )
        n += 1

    chemin_montage = os.path.abspath(
        os.path.join(DOSSIER_SORTIE, "lettres_montage.png")
    )
    cv2.imwrite(chemin_montage, montage(lettres))
    print(f"{n} plaques traitées.")
    print(f"Montage des lettres : {chemin_montage}")


if __name__ == "__main__":
    main()
