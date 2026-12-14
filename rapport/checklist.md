# Checklist cahier des charges - Sujet 15

## Exigences obligatoires
- [x] 1. Localisation de la plaque (YOLO best.pt)
- [x] 2. Redressement automatique (lot valid de 20 revu visuellement : 19 angles estimés par caractères et 1 par lignes Hough)
- [x] 3. Segmentation des groupes numéro/code (contours comme base, projection verticale pour les boîtes de secours; validation sur 51 images, corrections en cours)
- [x] 3. Isolation de la lettre arabe (crops de secours 05 et 11 resserrés; montage des 20 premières images contrôlé)
- [x] 3. Reconnaissance : chiffres
- [x] 3. Reconnaissance : lettre arabe
- [x] 4. Format numéro | lettre | code
- [x] 4. Vérification de cohérence (lettre standard et code régional 1–89)

Le pipeline OCR est implémenté et évalué, mais les taux ci-dessous montrent que la reconnaissance n'est pas parfaite. Le validateur vérifie les lettres autorisées des plaques standard et limite le code régional à 1–89 sans zéro initial. Il ne vérifie pas l'affectation administrative d'un code ni son statut légal historique; les références publiques utilisées ne sont pas des textes juridiques officiels.

## Données
- [x] Dataset public (Roboflow, déjà utilisé)
- [ ] 50 photos personnelles (à collecter plus tard, avec l’accord des propriétaires)

## Évaluation
- [x] Taux de localisation correcte (validation : 212/213 = 99,5 %; test : 54/54 = 100 %, IoU >= 0,5 et confiance >= 0,25)
- [x] Taux de lecture au caractère (mesures exploratoires ci-dessus)
- [x] Taux de lecture à la plaque entière (15/20 = 75 % sur les références disponibles; objectif indicatif > 80 % non atteint, il manque une plaque)
- [x] Analyse visuelle de 10 échecs OCR (lettres non reconnues)
- [x] Vérifier les comptages de segmentation sur les 51 images annotées et produire les vues de contrôle
- [x] Finaliser la revue des désaccords de comptage; un échec de segmentation reste sur l'image floue de la ligne 43

Évaluation finale de la localisation sur le split `test` (9 décembre 2026), effectuée une seule fois après gel du pipeline : le modèle `runs/detect/plate_model-4/weights/best.pt` localise correctement 54/54 plaques (100 %) au seuil de confiance 0,25 et avec IoU >= 0,5. Les 54 images ont une annotation; aucune détection n'a été manquée. L'IoU minimum est 0,533 et la confiance minimum 0,745. Cette mesure reprend le critère de localisation du projet; elle ne représente pas les métriques mAP standard. Détail par image : [evaluation_localisation_test](../runs/evaluation_localisation_test/resultats.csv).

Évaluation initiale de segmentation sur les 51 annotations de `data/verite_terrain.csv`, avec la détection YOLO, le redressement automatique et la méthode par contours (et ses boîtes de secours) : numéro 45/51, code 41/51, les deux comptages corrects 39/51. Une image échouait à trouver le format. Le CSV et le montage initiaux sont conservés dans [evaluation_segmentation_51](../runs/evaluation_segmentation_51/).

Itération 1 : quand le code principal ne trouve qu'un seul chiffre, la segmentation compare une proposition issue de la bande de texte; elle n'est retenue que si les deux boîtes du code sont alignées et de dimensions cohérentes. Le filtrage est fondé sur la géométrie des boîtes, pas sur les annotations. Après réévaluation, les comptages sont corrects pour le numéro sur 46/51 images, pour le code sur 44/51, et pour les deux groupes sur 42/51 (82,4 %). Les lignes 31, 35 et 47 sont corrigées, sans régression de comptage sur les 51 images. Il reste 9 divergences : lignes 5, 20, 21, 22, 36, 39, 43, 45 et 48. Une image échoue toujours à trouver le format. Les résultats actuels sont dans [evaluation_segmentation_51_corrigee](../runs/evaluation_segmentation_51_corrigee/). Cette mesure évalue les comptages, pas l'IoU des boîtes ni la qualité OCR; l'OCR n'a pas encore été réévalué après ce changement.

Itération suivante : une projection verticale locale est utilisée uniquement si ses deux segments sont cohérents et ancrés par les candidats de contour. Sur le run complet, les comptages sont conformes pour le numéro sur 46/51, pour le code sur 48/51, et pour les deux groupes sur 45/51, sans régression par rapport au run immédiatement précédent. Les codes des lignes 21, 22 et 48 sont maintenant comptés correctement; les lignes 21 et 48 sont entièrement conformes. Il reste 6 images divergentes : ligne 5 (code 1/2), ligne 20 (numéro 5/4), ligne 22 (numéro 4/5), ligne 39 (numéro 4/5 et code 1/2), ligne 43 (format introuvable) et ligne 45 (numéro 5/4). Les lignes 20 et 45 montrent cinq candidats de numéro dans les vues, mais leurs annotations indiquent quatre : vérifier la vérité terrain avant de supprimer des boîtes. La ligne 43 est très floue. CSV et vues de cette itération : [evaluation_segmentation_51_corrigee4](../runs/evaluation_segmentation_51_corrigee4/). Cette évaluation porte sur le nombre de boîtes, pas sur leur IoU ni sur l'OCR; l'OCR n'a pas été relancé.

Retour visuel et run précédent (avant correction de l'annotation ligne 21) : la ligne 5 est gênée par l'éclairage; la ligne 20 est trop sombre/illisible; la ligne 22 est floue et les groupes numéro, lettre et code difficiles à distinguer; la ligne 39 est jugée nette; la ligne 43 est floue; la ligne 45 est sombre/floue mais jugée correctement segmentée visuellement. Pour la ligne 39, une projection verticale ancrée aux candidats de contour récupère un chiffre manquant dans le numéro et le second chiffre du code. Le run `evaluation_segmentation_51_corrigee6` donnait alors numéro 47/51, code 49/51 et les deux comptages corrects 46/51. L'utilisatrice a ensuite confirmé que la plaque des lignes 21 et 22 comporte 5 chiffres; l'annotation de la ligne 21 a été corrigée de 4 à 5 dans `data/verite_terrain.csv`. Les cas flous/sombres sont à signaler comme limites visuelles, pas à « corriger » en inventant des caractères. Cette mesure évalue les comptages, pas l'IoU ni l'OCR.

Itération suivante : la projection locale récupère le chiffre qui touchait la zone de lettre sur les variantes de la plaque des lignes 21 et 22; les deux sont maintenant segmentées en 5 chiffres et 2 chiffres de code. Après mise à jour de la vérité terrain de la ligne 21 et réévaluation sur 51 images, les résultats sont numéro 48/51, code 49/51 et les deux comptages corrects 47/51. Il reste quatre désaccords de comptage : ligne 5 (code attendu 2, un candidat détecté; éclairage difficile), ligne 20 (numéro attendu 4, cinq candidats; image jugée trop sombre), ligne 43 (format introuvable; floue) et ligne 45 (numéro attendu 4, cinq candidats; l'utilisatrice juge la segmentation visuellement correcte, donc annotation à revérifier). CSV et vues de cette itération : [evaluation_segmentation_51_corrigee7](../runs/evaluation_segmentation_51_corrigee7/). L'OCR a depuis été réévalué avec la segmentation actualisée; voir le bilan ci-dessous.

Évaluation exploratoire sur 20 images : les références numéro/code de `src/lecture.py` ont été relues visuellement sur les crops debug, et les lettres ont été comparées à `data/verite_terrain.csv`. Après ajout du vote OCR pour le code régional, les résultats sont : numéro 15/20, code 20/20, paire numéro+code 15/20, lettre 19/20 et plaque complète 15/20. Le numéro reste inchangé; ses erreurs se trouvent aux indices 06, 07, 11, 14 et 18. Le vote compare EasyOCR (`readtext` et `recognize`) sur cinq prétraitements, avec une longueur attendue issue du comptage de segmentation lorsqu’il est plausible. Sur cet échantillon, le code passe de 17/20 à 20/20 et la paire numéro+code de 12/20 à 15/20. Les prédictions et crops sont conservés dans `runs/ocr_code_consensus_20/`; le montage des exemples corrigés est `runs/ocr_code_consensus_20/exemples_codes_corriges.png`. Ces résultats restent limités aux 20 images annotées.

Essai A/B du 4 décembre 2026 sur les mêmes 20 images, avant le vote OCR du code : contours = numéro 15/20, code 17/20, paire 12/20; projection = 15/20, 17/20 et 12/20. La projection corrige le code aux indices 03 et 19 et le numéro à l’indice 14, mais dégrade le code aux indices 10 et 12 ainsi que le numéro à l’indice 13. Le mode `--segmentation projection` reste donc expérimental; le mode contours reste le défaut. Ces scores utilisent les références numéro/code relues visuellement et restent limités à cet échantillon de 20 images.

Correction de segmentation (résultat historique sur le premier échantillon de 20 images) : les boîtes de secours avaient été affinées par projection verticale et le compte-rendu précédent rapportait 20/20 comptages conformes. La réévaluation récente ne reproduit pas ce résultat : sur les 20 premières lignes, les deux comptages sont corrects sur 18/20 (écarts aux lignes 5 et 20). Les cinq annotations OCR en erreur (indices 06, 08, 11, 13 et 14) avaient été vérifiées sur les photos d’origine. Sur ces 20 images, le pipeline OCR avec CLAHE sur la lettre donne 15/20 exactes; sans CLAHE sur la lettre seulement, il donne 19/20 (95 %) (`runs/ocr_letter_no_clahe_20261204/resultats.csv`). L’unique erreur OCR restante est l’indice 07 : alif → ش. L’ajout d’un seuillage adaptatif n’a pas amélioré le score. Les résultats OCR restent exploratoires; ils n’ont pas été recalculés après l’itération 1 de segmentation.

Run complet avec vote OCR (`runs/ocr_valid_code_consensus_full/resultats.csv`) : 212/213 plaques détectées (99,5 %); parmi les 212 détectées, 10 lettres sont non reconnues. Le formatage produit 212/212 chaînes `numéro | lettre | code`; l'ancien validateur en considérait 199/212 structurellement cohérentes. En recalculant les mêmes prédictions avec le validateur corrigé (alphabet standard et code 1–89), le score est 178/212; l'OCR n'a pas été relancé pour ce recalcul. Sur les 51 images annotées dans `data/verite_terrain.csv`, l'ancien run compte 43 lettres exactes (84,3 %), avec les mêmes huit désaccords qu’au run précédent (indices à partir de zéro, ordre du CSV) : 07 alif → ش, 32 ba → ج, 36 ha → ?, 40 ba → أ, 42 ba → أ, 45 alif → د, 46 ba → أ et 49 ba → أ. Le code OCR a changé 43 lectures par rapport au run précédent, mais les références complètes numéro/code ne couvrent que les 20 premières images : le score de plaque complète ne peut pas être extrapolé au reste du dataset.

Analyse visuelle des 10 lettres non reconnues dans le run complet (numéros de ligne 1-based) :

| Ligne | Image | Observation sur l’image et le crop lettre |
|---:|---|---|
| 37 | `IMG-20200725-WA0196` | Glyphe petit (crop estimé à 27×28 px), mais l’annotation indique `ha` et « nette » : échec OCR malgré une lettre visible. |
| 66 | `IMG-20200728-WA0109` | Crop estimé à 52×105 px, surtout vide avec un trait près du bord; fenêtre probablement mal centrée ou glyphes coupés. |
| 84 | `IMG-20200728-WA0235` | Crop estimé à 31×119 px, très haut et contenant du fond autour d’une plaque oblique; géométrie/redressement probablement en cause. |
| 122 | `IMG_0078-2` | Image sombre, bruitée et floue; contraste faible. |
| 132 | `IMG_0165` | Plaque éloignée et floue; crop estimé à 23×39 px, résolution insuffisante. |
| 152 | `IMG_0363` | Crop estimé à 11×25 px, extrêmement étroit; extraction probablement tronquée. |
| 178 | `IMG_0630` | Plaque de nuit et oblique; crop estimé à 35×150 px, très haut et avec du fond. |
| 183 | `IMG_0685` | Image sombre; crop estimé à 30×82 px, glyphe peu contrasté avec du fond. |
| 188 | `IMG_0707` | Image de nuit et oblique; crop estimé à 25×27 px, glyphe flou et petit. |
| 202 | `VID-20200725-WA0346-07` | Image extraite d’une vidéo; crop estimé à 27×25 px, détail limité et compression/mouvement possibles. |

Ce diagnostic est qualitatif : une seule de ces dix images a une lettre annotée individuellement (`ha` pour la ligne 37). Les neuf autres nécessitent des annotations de lettre pour confirmer si l’OCR est faux et mesurer le taux exact; les causes visuelles ci-dessus sont des hypothèses fondées sur les crops.

Réévaluation OCR après les derniers changements de segmentation (`runs/ocr_valid_segmentation_corrigee/resultats.csv`, 8 décembre 2026) : 212/213 plaques détectées et 199/212 formats cohérents selon l'ancien validateur; le recalcul avec le validateur corrigé donne 185/212, sans relancer l'OCR. Sur les 20 plaques dont les transcriptions numéro/code ont été vérifiées, les scores restent numéro 15/20, code 20/20, numéro+code 15/20 et plaque complète 15/20; la lettre est exacte sur 19/20. Sur les 51 lignes ayant une annotation de lettre, 40/51 lettres sont exactes, contre 43/51 au run précédent. Trois prédictions ont changé et sont désormais erronées : indices 20 et 21 (alif → ط) et 38 (alif → ش). Revue visuelle des crops : l'utilisatrice confirme alif pour l'image 21; l'image 22 est un doublon de la même plaque. Pour l'image 39, le crop OCR a sélectionné un chiffre 4 au lieu de la lettre; l'annotation existante indique alif et la photo entière semble cohérente avec cette annotation. Le défaut observé est donc l'extraction de la zone lettre, pas une raison de modifier les annotations. Les annotations numéro/code de `data/verite_terrain.csv` indiquent des comptages, pas les transcriptions complètes.

Après correction ciblée du recadrage de lettre (`runs/ocr_valid_lettre_corrigee2/resultats.csv`, 8 décembre 2026) : les résultats couvrent bien les 213 images; 212 plaques sont détectées et l'ancien validateur en jugeait 199/212 cohérentes. Le recalcul des mêmes prédictions avec le validateur corrigé donne 185/212, sans relancer l'OCR. Sur les 20 plaques aux transcriptions numéro/code vérifiées, les scores du run historique restent 15/20 pour le numéro, 20/20 pour le code, 15/20 pour la paire numéro+code et 15/20 pour la plaque complète. Sur les 51 lettres annotées, le score historique est 41/51 (80,4 %). L’unique changement concerne l’image 39 (indice 38) : le crop ne prend plus le chiffre 4, et l’OCR lit désormais alif, conformément à l’annotation; aucune prédiction correcte de ces 51 images n’a régressé. Les images 21 et 22, deux vues de la même plaque, restent lues ط au lieu d’alif confirmé; elles demeurent des erreurs OCR à traiter séparément. Ces scores de reconnaissance sont antérieurs à l'élargissement de l'alphabet OCR.

Après correction de l'alphabet autorisé, un nouveau run OCR sur les 20 premières images conserve les scores numéro 15/20, code 20/20, lettre 19/20 et plaque complète 15/20. Les scores globaux sur 213 images et 51 lettres restent ceux des runs précédents; ils n'ont pas été recalculés avec le nouvel alphabet.

Format et cohérence : les 212 plaques détectées du run complet avec vote OCR (`runs/ocr_valid_code_consensus_full/resultats.csv`) produisent toutes une chaîne `numéro | lettre | code` (212/212). Le validateur accepte 1 à 5 chiffres ASCII, une lettre autorisée sur les plaques standard et un code régional de 1 à 89. Le nouveau contrôle donne 178/212 résultats cohérents sur ce run et 185/212 sur le run `ocr_valid_lettre_corrigee2`; ce sont des recalculs sur CSV, sans nouvelle reconnaissance. Il rejette les codes hors de cette plage, mais n'établit pas l'affectation administrative ni le statut juridique historique du code; les références publiques utilisées ne sont pas des textes juridiques officiels.

Revue finale de ces quatre cas (9 décembre 2026) : les images des lignes 4 et 5 sont pratiquement identiques (différence absolue moyenne des pixels : 0,016) et montrent un seul caractère dans le code; l'annotation de la ligne 5 a donc été corrigée de 2 à 1, cohérente avec la ligne 4. Les photos des lignes 20 et 45 montrent chacune cinq chiffres lisibles (23980 et 67043); leurs annotations de nombre ont été corrigées de 4 à 5. Après ces corrections de vérité terrain, l'évaluation sur 51 images donne 50/51 comptages conformes pour le numéro, 50/51 pour le code et 50/51 pour les deux groupes ensemble (98,0 %). Le seul échec restant est la ligne 43 : la plaque est floue et la segmentation ne trouve aucun candidat; cette limite est conservée et aucun caractère n'est inventé. Résultats et vues : [evaluation_segmentation_51_revue_finale](../runs/evaluation_segmentation_51_revue_finale/).

## Extension (une seule)
- [x] Comparaison de deux moteurs d'OCR (EasyOCR vs Tesseract, `src/comparer_ocr.py`)

Comparaison du 9 décembre 2026 (`runs/comparaison_ocr/`) : même chaîne (YOLO, redressement automatique, segmentation par contours, mêmes zones prétraitées extraites une seule fois), seule l'étape de reconnaissance change. Tesseract 5 utilise les modèles `eng` et `ara` du dépôt officiel `tessdata` (psm 7 pour les chiffres, psm 10 pour la lettre, repli Otsu). Les 51 plaques annotées sont toutes détectées.

| Mesure | EasyOCR | Tesseract |
|---|---|---|
| Numéro exact (20 plaques transcrites) | 15/20 (75,0 %) | 6/20 (30,0 %) |
| Code exact (20) | 20/20 (100 %) | 7/20 (35,0 %) |
| Précision par caractère, numéro + code (20) | 96,1 % | 43,3 % |
| Lettre arabe exacte (51) | 41/51 (80,4 %) | 13/51 (25,5 %) |
| Plaque entière exacte (20) | 15/20 (75,0 %) | 0/20 (0 %) |
| Temps moyen de reconnaissance / plaque (CPU) | 2354 ms | 783 ms |
| Lectures douteuses (validateur corrigé, 51) | 3/51 (5,9 %) | 46/51 (90,2 %) |

Analyse : EasyOCR est nettement plus précis; Tesseract est environ trois fois plus rapide. Les zones sont petites, agrandies et parfois peu contrastées : la détection CRAFT et la reconnaissance CRNN d'EasyOCR, entraînées sur du texte de scène, y sont plus robustes que le moteur LSTM de Tesseract, conçu d'abord pour du texte de document propre. Sur la lettre arabe, Tesseract est le plus faible : son modèle `ara` est entraîné sur des lignes de texte, alors qu'ici il doit lire un caractère isolé (psm 10). Il renvoie souvent une chaîne vide ou un autre caractère. Limite de la comparaison : le prétraitement et le vote sur cinq variantes ont été mis au point pour EasyOCR, tandis que Tesseract n'a que deux variantes (brut et Otsu). L'écart mesure donc aussi ce réglage, et Tesseract pourrait progresser avec un prétraitement dédié (binarisation, inversion, marges). Les scores numéro/code restent limités aux 20 plaques transcrites. Les taux de cohérence ci-dessus ont été recalculés à partir des sorties enregistrées avec le validateur corrigé; les moteurs OCR n'ont pas été réexécutés pour cette mise à jour.

## Livrables
- [x] Code Python documenté + README (README réécrit le 9 décembre 2026)
- [x] Rapport de 10 à 15 pages (rédigé; reste nom, date, annexe C et export PDF)
- [ ] Vidéo de 2 à 3 minutes
- [ ] Slides de soutenance (10 min)

## Dates
- Remise visée : 28/12/2026 (limite : 31/12/2026)
- Soutenance : 4 au 8/01/2027