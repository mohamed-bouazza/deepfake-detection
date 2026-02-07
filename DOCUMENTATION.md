# 📁 Deepfake Detection System - Documentation Complète

## 📋 Table des Matières
1. [Vue d'ensemble](#vue-densemble)
2. [Architecture du Projet](#architecture-du-projet)
3. [Technologies Utilisées](#technologies-utilisées)
4. [Structure des Fichiers](#structure-des-fichiers)
5. [Backend - Analyse Détaillée](#backend---analyse-détaillée)
6. [Frontend - Analyse Détaillée](#frontend---analyse-détaillée)
7. [Pipeline de Détection](#pipeline-de-détection)
8. [API Endpoints](#api-endpoints)
9. [Comment Exécuter le Projet](#comment-exécuter-le-projet)
10. [État d'Achèvement](#état-dachèvement)

---

## 🎯 Vue d'ensemble

Ce projet est une **application web full-stack pour la détection de deepfakes** (images et vidéos manipulées par IA). Il utilise des techniques de deep learning avancées pour analyser les médias et déterminer leur authenticité.

### Fonctionnalités Principales
- ✅ **Détection d'images** : Analyse d'images pour détecter les manipulations
- ✅ **Détection de vidéos** : Analyse frame par frame des vidéos
- ✅ **Visualisation GradCAM** : Heatmaps montrant les régions suspectes
- ✅ **Analyse multi-modale** : Combine analyse CNN spatiale + analyse fréquentielle DCT
- ✅ **Interface utilisateur moderne** : Front-end React avec design moderne

---

## 🏗️ Architecture du Projet

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FRONTEND (React + Vite)                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │
│  │ FileUpload  │  │AnalysisResult│ │VideoResults │  │HeatmapViewer│ │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘ │
│                              │                                       │
│                     HTTP/REST API (Axios)                            │
└─────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        BACKEND (FastAPI)                             │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │                    API Layer (/api/v1/)                         ││
│  │  ┌─────────────────┐          ┌─────────────────┐               ││
│  │  │  Upload Router  │          │ Analysis Router │               ││
│  │  │  POST /upload/  │          │ POST /analyze/  │               ││
│  │  └─────────────────┘          └─────────────────┘               ││
│  └─────────────────────────────────────────────────────────────────┘│
│                               │                                      │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │                    Detection Pipeline                           ││
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          ││
│  │  │Face Detector │  │   CNN Model  │  │Freq Analyzer │          ││
│  │  │   (MTCNN)    │  │(EfficientNet)│  │   (DCT+CNN)  │          ││
│  │  └──────────────┘  └──────────────┘  └──────────────┘          ││
│  │                          │                  │                   ││
│  │                    ┌─────┴──────────────────┴─────┐             ││
│  │                    │       Fusion Module          │             ││
│  │                    │  (Weighted Average/Learned)  │             ││
│  │                    └──────────────────────────────┘             ││
│  │                               │                                  ││
│  │                    ┌──────────┴──────────┐                      ││
│  │                    │   GradCAM Explainer │                      ││
│  │                    └─────────────────────┘                      ││
│  └─────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technologies Utilisées

### Backend
| Technologie | Version | Description |
|-------------|---------|-------------|
| **Python** | 3.8+ | Langage de programmation |
| **FastAPI** | 0.109.0 | Framework web asynchrone |
| **PyTorch** | ≥2.0.0 | Framework deep learning |
| **torchvision** | ≥0.15.0 | Utilitaires vision PyTorch |
| **timm** | 0.9.12 | Modèles pré-entraînés (EfficientNet) |
| **facenet-pytorch** | 2.5.3 | Détection de visages (MTCNN) |
| **OpenCV** | 4.8.1 | Traitement d'images/vidéos |
| **scipy** | 1.11.4 | Analyse DCT |
| **pytorch-grad-cam** | 1.5.0 | Visualisation GradCAM |
| **uvicorn** | 0.27.0 | Serveur ASGI |

### Frontend
| Technologie | Version | Description |
|-------------|---------|-------------|
| **React** | 18.2.0 | Bibliothèque UI |
| **Vite** | 5.0.8 | Build tool |
| **Axios** | 1.6.0 | Client HTTP |
| **TailwindCSS** | 3.4.0 | Framework CSS |

---

## 📂 Structure des Fichiers

```
Deep fake/
├── backend/
│   ├── run.py                      # Point d'entrée du serveur
│   ├── requirements.txt            # Dépendances Python
│   ├── checkpoints/                # Modèles entraînés (VIDE)
│   └── src/
│       ├── __init__.py
│       ├── main.py                 # Application FastAPI
│       ├── core/
│       │   ├── __init__.py
│       │   └── config.py           # Configuration (Pydantic Settings)
│       ├── api/
│       │   └── v1/
│       │       ├── upload/         # Endpoints upload
│       │       │   ├── router.py
│       │       │   ├── schemas.py
│       │       │   └── service.py
│       │       └── analysis/       # Endpoints analyse
│       │           ├── router.py
│       │           └── schemas.py
│       ├── models/                 # Modèles de détection
│       │   ├── cnn_detector.py     # EfficientNet-B4
│       │   ├── frequency_analyzer.py # Analyse DCT
│       │   ├── fusion_module.py    # Fusion des prédictions
│       │   ├── face_detector.py    # Détection MTCNN
│       │   └── gradcam.py          # Visualisation
│       ├── services/
│       │   ├── detection_pipeline.py # Pipeline complet
│       │   └── preprocessing.py    # Prétraitement images/vidéos
│       ├── training/               # Scripts d'entraînement
│       │   ├── dataset.py
│       │   ├── trainer.py
│       │   ├── train_cnn.py
│       │   ├── train_frequency.py
│       │   └── train_fusion.py
│       └── uploads/                # Fichiers uploadés
│
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    ├── tailwind.config.js
    ├── postcss.config.js
    └── src/
        ├── main.jsx                # Point d'entrée React
        ├── App.jsx                 # Composant principal
        ├── index.css               # Styles globaux
        ├── services/
        │   └── api.js              # Client API
        └── components/
            ├── FileUpload.jsx      # Upload de fichiers
            ├── AnalysisResult.jsx  # Résultats d'analyse
            ├── VideoResults.jsx    # Résultats vidéo
            ├── HeatmapViewer.jsx   # Visualisation heatmap
            └── ProgressBar.jsx     # Barre de progression
```

---

## 🔧 Backend - Analyse Détaillée

### 1. Détecteur CNN (`cnn_detector.py`)

```python
class DeepfakeCNN(nn.Module):
    """
    Détecteur basé sur EfficientNet-B4.
    
    Architecture:
    - Backbone: EfficientNet-B4 pré-entraîné sur ImageNet
    - Classification head personnalisée pour binaire (real/fake)
    
    Propriétés EfficientNet-B4:
    - Taille d'entrée: 380x380
    - Features de sortie: 1792 dimensions
    - Paramètres: ~19M
    """
```

**Fonctionnalités clés:**
- Transfer learning depuis ImageNet
- Dropout pour régularisation (0.5)
- Classification binaire (réel/fake)
- Extraction de features pour fusion

### 2. Analyseur de Fréquences (`frequency_analyzer.py`)

```python
class DCTExtractor:
    """
    Extracteur de caractéristiques DCT (Discrete Cosine Transform).
    
    Efficace car:
    - Les GANs créent des artefacts distinctifs en fréquence
    - Les artefacts de compression laissent des traces
    - Les deepfakes ont souvent des patterns haute-fréquence anormaux
    """
```

**Pipeline:**
1. Division de l'image en blocs 8x8 (comme JPEG)
2. Calcul DCT 2D sur chaque bloc
3. Extraction des coefficients en ordre zigzag
4. Classification par CNN 1D

### 3. Module de Fusion (`fusion_module.py`)

**Méthodes de fusion disponibles:**

| Méthode | Description |
|---------|-------------|
| `weighted_average` | Moyenne pondérée apprenante (par défaut 60% CNN, 40% fréquence) |
| `learned` | Fusion par attention multi-tête |
| `confidence` | Pondération par confiance de chaque modèle |

### 4. Pipeline de Détection (`detection_pipeline.py`)

```python
class DeepfakeDetector:
    """
    Pipeline complet orchestrant:
    1. Détection de visages (MTCNN)
    2. Analyse CNN (EfficientNet-B4)
    3. Analyse fréquentielle (DCT + CNN)
    4. Fusion des prédictions
    5. Génération de heatmaps (GradCAM)
    """
```

---

## 🎨 Frontend - Analyse Détaillée

### Composants React

#### 1. `App.jsx` - Composant Principal
- Gestion de l'état global (fichier, résultats, erreurs)
- Orchestration upload → analyse → affichage
- Design moderne avec gradient et glassmorphism

#### 2. `FileUpload.jsx`
- Drag & drop pour images et vidéos
- Validation des types de fichiers
- Preview du fichier sélectionné

#### 3. `AnalysisResult.jsx`
- Affichage du verdict (REAL/FAKE)
- Scores de confiance avec jauges visuelles
- Détails CNN vs Fréquence

#### 4. `VideoResults.jsx`
- Résultats agrégés pour vidéos
- Graphique des scores par frame
- Identification de la frame la plus suspecte

#### 5. `HeatmapViewer.jsx`
- Modal pour visualisation GradCAM
- Overlay sur l'image originale
- Indication des régions suspectes

---

## 🔌 API Endpoints

### Upload

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/upload/image` | Upload une image (max 50MB) |
| `POST` | `/api/v1/upload/video` | Upload une vidéo (max 500MB) |
| `DELETE` | `/api/v1/upload/{file_id}` | Supprime un fichier |

### Analysis

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/analyze/image/{file_id}` | Analyse une image |
| `POST` | `/api/v1/analyze/video/{file_id}` | Analyse une vidéo |
| `GET` | `/api/v1/analyze/heatmap/{file_id}` | Génère une heatmap |

### Utilities

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Vérification de santé |
| `GET` | `/config` | Configuration publique |
| `GET` | `/docs` | Documentation Swagger |

---

## 🚀 Comment Exécuter le Projet

### Prérequis
- Python 3.8 ou supérieur
- Node.js 18 ou supérieur
- GPU NVIDIA avec CUDA (recommandé, sinon CPU)

### Étape 1: Installation du Backend

```bash
# Naviguer vers le dossier backend
cd "C:\Users\mohamed\.gemini\antigravity\scratch\Deep fake\backend"

# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement (Windows)
venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

### Étape 2: Lancement du Backend

```bash
# Dans le dossier backend avec l'environnement activé
python run.py
```

Le serveur démarrera sur `http://localhost:8000`
- Documentation Swagger: `http://localhost:8000/docs`
- Documentation ReDoc: `http://localhost:8000/redoc`

### Étape 3: Installation du Frontend

```bash
# Dans un nouveau terminal, naviguer vers le frontend
cd "C:\Users\mohamed\.gemini\antigravity\scratch\Deep fake\frontend"

# Installer les dépendances
npm install
```

### Étape 4: Lancement du Frontend

```bash
npm run dev
```

Le frontend démarrera sur `http://localhost:5173`

### Étape 5: Utilisation

1. Ouvrir `http://localhost:5173` dans votre navigateur
2. Glisser-déposer une image ou vidéo
3. Cliquer sur "Analyze for Deepfakes"
4. Consulter les résultats et la heatmap

---

## ⚠️ État d'Achèvement

### ✅ Complété
- [x] Architecture backend FastAPI complète
- [x] Modèle CNN (EfficientNet-B4)
- [x] Analyseur de fréquences DCT
- [x] Module de fusion
- [x] Pipeline de détection complet
- [x] API RESTful avec endpoints upload/analyse
- [x] Frontend React moderne
- [x] Composants UI (upload, résultats, heatmap)
- [x] Intégration frontend-backend
- [x] Scripts d'entraînement

### ⚠️ À Compléter pour Production

| Élément | État | Action Requise |
|---------|------|----------------|
| **Modèles pré-entraînés** | ❌ Manquant | Le dossier `checkpoints/` est vide. Il faut soit entraîner les modèles, soit télécharger des checkpoints |
| **Dataset** | ❌ Non fourni | Besoin d'un dataset d'images real/fake pour l'entraînement |
| **Tests** | ❌ Absents | Ajouter des tests unitaires et d'intégration |
| **Docker** | ❌ Non configuré | Ajouter Dockerfile et docker-compose |

### Comment Entraîner les Modèles

```bash
# 1. Préparer un dataset avec structure:
# dataset/
#   ├── train/
#   │   ├── real/
#   │   └── fake/
#   └── val/
#       ├── real/
#       └── fake/

# 2. Entraîner le modèle CNN
python -m src.training.train_cnn --data-dir ./dataset

# 3. Entraîner l'analyseur de fréquences
python -m src.training.train_frequency --data-dir ./dataset

# 4. Entraîner le module de fusion
python -m src.training.train_fusion --data-dir ./dataset
```

---

## 📊 Diagramme de Séquence - Analyse d'Image

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant API
    participant Detector
    participant CNN
    participant FreqAnalyzer
    participant Fusion

    User->>Frontend: Upload Image
    Frontend->>API: POST /upload/image
    API-->>Frontend: file_id

    User->>Frontend: Click Analyze
    Frontend->>API: POST /analyze/image/{file_id}
    
    API->>Detector: detect_image(path)
    Detector->>Detector: Load & preprocess image
    Detector->>Detector: Face detection (MTCNN)
    
    Detector->>CNN: Forward pass (EfficientNet-B4)
    CNN-->>Detector: cnn_logits, cnn_score
    
    Detector->>FreqAnalyzer: Extract DCT features
    FreqAnalyzer->>FreqAnalyzer: Block DCT computation
    FreqAnalyzer-->>Detector: freq_features
    Detector->>FreqAnalyzer: Classify
    FreqAnalyzer-->>Detector: freq_logits, freq_score
    
    Detector->>Fusion: Fuse predictions
    Fusion-->>Detector: fusion_score
    
    Detector->>Detector: Generate GradCAM heatmap
    Detector-->>API: DetectionResult
    
    API-->>Frontend: JSON Response
    Frontend-->>User: Display Results + Heatmap
```

---

## 📝 Configuration

### Variables d'Environnement (Backend)

Créer un fichier `.env` dans `backend/`:

```env
# Server
HOST=0.0.0.0
PORT=8000
DEBUG=true

# Detection
CONFIDENCE_THRESHOLD=0.5
IMAGE_SIZE=380
VIDEO_SAMPLE_FRAMES=32

# Paths
UPLOAD_DIR=src/uploads
MODEL_DIR=checkpoints
```

### Variables d'Environnement (Frontend)

Créer un fichier `.env` dans `frontend/`:

```env
VITE_API_URL=http://localhost:8000
```

---

## 🎓 Références Techniques

1. **EfficientNet**: Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.
2. **DCT Analysis**: Frank, J., et al. (2020). Leveraging Frequency Analysis for Deep Fake Image Recognition.
3. **GradCAM**: Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks.
4. **MTCNN**: Zhang, K., et al. (2016). Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks.

---

*Documentation générée le 04/02/2026*
