from ultralytics import YOLO

def main():
    # 1. Charger un modèle YOLOv8 nano pré-entraîné
    model = YOLO("yolov8n.pt")

    # 2. Lancer l'entraînement sur ton dataset de plaques marocaines
    results = model.train(
        data="data/images/data.yaml",  # Le chemin exact vers ton fichier data.yaml
        epochs=50,                     # Nombre d'époques souhaité
        imgsz=640,                     # Taille des images
        batch=16,                      # Taille des lots
        name="plate_model"             # Nom du dossier de sauvegarde
    )

    print("Entraînement YOLO terminé avec succès !")

if __name__ == '__main__':
    main()