# test_model.py
from ultralytics import YOLO
import json
import cv2
import os
import traceback

print('Test du modèle YOLO...')

# Vérifier que les fichiers existent
if not os.path.exists('models/weights/best.pt'):
    print('ERREUR: Fichier best.pt non trouvé')
    exit()

if not os.path.exists('samples/street.jpg'):
    print('ERREUR: Image street.jpg non trouvée')
    exit()

try:
    # Charger le modèle
    model = YOLO('models/weights/best.pt')
    print('✓ Modèle YOLO chargé')
    
    # Faire une prédiction
    results = model('samples/street.jpg')
    print('✓ Inférence terminée')
    
    # Extraire les détections
    detections = []
    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                detection = {
                    'bbox': [round(float(x), 2) for x in box.xyxy[0].tolist()],
                    'confidence': round(float(box.conf[0]), 3),
                    'class': int(box.cls[0]),
                    'class_name': result.names[int(box.cls[0])]
                }
                detections.append(detection)
    
    print(f'✓ {len(detections)} détections trouvées')
    
    # Afficher un résumé
    if detections:
        unique_classes = list(set([d['class_name'] for d in detections]))
        print(f'Classes détectées: {unique_classes}')
        
        print('\nExemples:')
        for i, det in enumerate(detections[:3]):
            print(f'  {i+1}. {det["class_name"]} ({det["confidence"]:.1%})')
    
    # Sauvegarder dans un fichier JSON
    output = {
        'image': 'street.jpg',
        'total_detections': len(detections),
        'unique_classes': unique_classes,
        'detections': detections[:10]  # Limiter à 10 pour lisibilité
    }
    
    with open('test_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print('\n✓ Fichier test_results.json créé')
    
except Exception as e:
    print(f'ERREUR: {e}')
    traceback.print_exc()
    input("Appuyez sur Entrée pour continuer...")