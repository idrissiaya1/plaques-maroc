from ultralytics import YOLO

def main():
    # 1. Charger ton meilleur modèle fraîchement entraîné
    # (On prend le 'best.pt' du dernier dossier d'entraînement 'plate_model-4')
    model = YOLO("runs/detect/plate_model-4/weights/best.pt")

    # 2. Tester le modèle sur une image de ton dossier de validation (ou une image de ton choix)
    # Remplace le chemin par l'image de ton choix dans ton dataset
    image_path = "data/images/valid/images/"  # <-- Mets le nom d'une vraie image ici

    # 3. Lancer la prédiction avec un seuil de confiance (conf=0.5)
    results = model.predict(source=image_path, conf=0.5, show=True)

    print("Prédiction terminée ! Regarde la fenêtre qui s'est ouverte avec le résultat.")

if __name__ == '__main__':
    main()
