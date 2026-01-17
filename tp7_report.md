# TP7 - Déploiement de modèle YOLO avec TorchServe

**Nom :** Wiem Doukali
**Date :** 17 janvier 2026  
**Cours :** Déploiement de Modèles de Computer Vision

## Objectif du TP
Déployer un modèle YOLO pour la détection d'objets en utilisant une architecture professionnelle :
- **TorchServe** comme backend d'inférence
- **FastAPI** comme API Gateway
- **Séparation des responsabilités** pour flexibilité

## Environnement Technique
- **OS :** Windows 10/11
- **Python :** 3.13.9
- **TorchServe :** 0.12.0
- **Ultralytics YOLOv8 :** 8.4.5
- **Modèle :** YOLO custom (`best.pt`, 57.3 MB)

## Structure du Projet
deploy-cv-yolo/
├── models/
│ ├── weights/best.pt # Poids YOLO
│ ├── model.py # Classe YOLOModel
│ ├── handler.py # Handler TorchServe
│ └── utils.py # Utilitaires
├── serving/torchserve/
│ ├── model-store/yolo.mar # Modèle packagé (41.1 MB)
│ └── config.properties # Configuration
├── api-gateway/
│ └── app/main.py # API FastAPI
└── samples/street.jpg # Image de test
## Bonus 2 : Pipeline CI/CD GitHub Actions ✅

### Configuration du Workflow
**Fichier :** `.github/workflows/ci.yml`

### Jobs du Pipeline
| Job | Description | Déclencheur |
|-----|-------------|-------------|
| `test-model` | Test du modèle YOLO | Push, PR |
| `package-torchserve` | Packaging TorchServe | Après test réussi |
| `export-onnx` | Export vers ONNX | Après test réussi |
| `build-docker` | Build image Docker | Après packaging réussi |
| `generate-report` | Génération rapport | Après tous les jobs |
| `pr-tests` | Tests sur PR | Pull Request |

### Artifacts Générés
| Artifact | Description | Conservation |
|----------|-------------|-------------|
| `test-results` | Résultats des tests | 7 jours |
| `torchserve-model` | Fichier `.mar` | 7 jours |
| `onnx-model` | Modèle ONNX | 7 jours |
| `onnx-test-results` | Résultats ONNX | 7 jours |
| `deployment-report` | Rapport final | 30 jours |

### Image Docker
- **Registry :** GitHub Container Registry (GHCR)
- **Image :** `ghcr.io/<user>/<repo>/yolo-serve:latest`
- **Tags automatiques :** SHA du commit, latest
- **Ports exposés :** 8000 (API), 8080-8082 (TorchServe)

### Variables d'Environnement
```yaml
env:
  MODEL_NAME: "yolo"
  DOCKER_IMAGE: "ghcr.io/${{ github.repository }}/yolo-serve:latest"