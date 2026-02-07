# Documentation Technique Complete - Application Deepfake Detection

## Vue d'Ensemble de l'Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FRONTEND (React)                                │
│                                Port: 5173                                    │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │
│  │ FileUpload  │───▶│    App.jsx   │───▶│AnalysisResult│   │ HeatmapViewer│  │
│  │  (Upload)   │    │ (Orchestrator)│   │ (Resultats) │   │   (Modal)    │  │
│  └─────────────┘    └──────┬───────┘    └─────────────┘    └─────────────┘  │
└────────────────────────────┼───────────────────────────────────────────────┘
                             │ API Calls (Axios)
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              BACKEND (FastAPI)                               │
│                                Port: 8000                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                         API Endpoints                                │   │
│  │  POST /api/v1/upload/image    POST /api/v1/analyze/image/{id}       │   │
│  │  POST /api/v1/upload/video    POST /api/v1/analyze/video/{id}       │   │
│  └───────────────────────────────┬─────────────────────────────────────┘   │
│                                  │                                          │
│  ┌───────────────────────────────▼─────────────────────────────────────┐   │
│  │                    DeepfakeDetector Pipeline                         │   │
│  │  ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐ │   │
│  │  │  Image   │──▶│Face Detection│──▶│  CNN Model   │──▶│  Fusion  │ │   │
│  │  │Preprocess│   │   (MTCNN)    │   │(EfficientNet)│   │  Module  │ │   │
│  │  └──────────┘   └──────────────┘   └──────────────┘   └────┬─────┘ │   │
│  │                                    ┌──────────────┐        │       │   │
│  │                                    │  Frequency   │────────┘       │   │
│  │                                    │  Analyzer    │                │   │
│  │                                    │  (DCT+CNN)   │                │   │
│  │                                    └──────────────┘                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. FRONTEND (React + Vite)

### 1.1 Structure des Fichiers

```
frontend/
├── src/
│   ├── main.jsx              # Point d'entree React
│   ├── App.jsx               # Composant principal (orchestrateur)
│   ├── index.css             # Styles Tailwind
│   ├── components/
│   │   ├── FileUpload.jsx    # Interface d'upload drag&drop
│   │   ├── AnalysisResult.jsx # Affichage resultats image
│   │   ├── VideoResults.jsx   # Affichage resultats video
│   │   ├── HeatmapViewer.jsx  # Modal visualisation heatmap
│   │   └── ProgressBar.jsx    # Barre de progression
│   └── services/
│       └── api.js            # Configuration Axios + endpoints
├── vite.config.js            # Config Vite avec proxy
└── package.json              # Dependances
```

### 1.2 Technologies Utilisees

| Technologie | Version | Role |
|-------------|---------|------|
| React | 18.2.0 | Framework UI |
| Vite | 5.0.8 | Build tool |
| Axios | 1.6.0 | Client HTTP |
| Tailwind CSS | 3.4.0 | Styling |

### 1.3 Flux Utilisateur Complet

```
1. Utilisateur selectionne une image/video
        │
        ▼
2. FileUpload.jsx valide le fichier
   - Verifie l'extension (jpg, png, mp4, etc.)
   - Verifie la taille (max 50MB image, 500MB video)
   - Cree un apercu local
        │
        ▼
3. Clic sur "Analyze for Deepfakes"
        │
        ▼
4. Upload vers le backend
   - POST /api/v1/upload/image (ou /video)
   - Affiche barre de progression
   - Recoit file_id du serveur
        │
        ▼
5. Analyse par le backend
   - POST /api/v1/analyze/image/{file_id}?generate_heatmap=true
   - Spinner "Analyzing..."
        │
        ▼
6. Affichage des resultats
   - AnalysisResult.jsx (image) ou VideoResults.jsx (video)
   - Verdict: DEEPFAKE (rouge) ou AUTHENTIC (vert)
   - Scores: CNN, Frequency, Fusion
   - Bouton pour voir le heatmap
```

### 1.4 Composants Principaux

#### App.jsx (Orchestrateur)
```javascript
// Etat central de l'application
const [file, setFile] = useState(null);           // Fichier selectionne
const [fileType, setFileType] = useState(null);   // 'image' ou 'video'
const [uploading, setUploading] = useState(false);
const [analyzing, setAnalyzing] = useState(false);
const [uploadProgress, setUploadProgress] = useState(0);
const [result, setResult] = useState(null);       // Resultats d'analyse
const [error, setError] = useState(null);
```

#### FileUpload.jsx (Upload)
- Interface drag-and-drop
- Validation des fichiers
- Apercu avant upload
- Formats supportes:
  - Images: JPG, PNG, WebP, BMP (max 50MB)
  - Videos: MP4, MOV, AVI, WebM (max 500MB)

#### AnalysisResult.jsx (Resultats Image)
- Verdict avec code couleur
- Score de confiance (%)
- Scores detailles: CNN, Frequency, Fusion
- Nombre de visages detectes
- Temps de traitement
- Bouton "View Heatmap"

---

## 2. BACKEND (FastAPI)

### 2.1 Structure des Fichiers

```
backend/
├── src/
│   ├── main.py                    # Point d'entree FastAPI
│   ├── core/
│   │   └── config.py              # Configuration globale
│   ├── api/
│   │   └── v1/
│   │       ├── upload/
│   │       │   ├── router.py      # Endpoints upload
│   │       │   └── service.py     # Logique upload
│   │       └── analysis/
│   │           └── router.py      # Endpoints analyse
│   ├── models/
│   │   ├── cnn_detector.py        # EfficientNet-B4
│   │   ├── frequency_analyzer.py  # DCT + FrequencyCNN
│   │   ├── fusion_module.py       # Module de fusion
│   │   ├── face_detector.py       # MTCNN
│   │   └── gradcam.py             # Generation heatmap
│   ├── services/
│   │   ├── detection_pipeline.py  # Pipeline principal
│   │   └── preprocessing.py       # Preprocessing images
│   └── training/
│       ├── train_cnn.py           # Entrainement CNN
│       ├── train_frequency.py     # Entrainement Frequency
│       ├── train_fusion.py        # Entrainement Fusion
│       ├── dataset.py             # Chargement donnees
│       └── trainer.py             # Classe d'entrainement
├── checkpoints/                   # Modeles entraines (.pth)
├── data/                          # Dataset d'entrainement
└── requirements.txt               # Dependances Python
```

### 2.2 Endpoints API

| Methode | Endpoint | Description | Parametres |
|---------|----------|-------------|------------|
| POST | `/api/v1/upload/image` | Upload image | `file` (multipart) |
| POST | `/api/v1/upload/video` | Upload video | `file` (multipart) |
| DELETE | `/api/v1/upload/{file_id}` | Supprimer fichier | `file_id` (path) |
| POST | `/api/v1/analyze/image/{file_id}` | Analyser image | `generate_heatmap` (query, default: true) |
| POST | `/api/v1/analyze/video/{file_id}` | Analyser video | `n_frames` (query, default: 32) |
| GET | `/api/v1/analyze/heatmap/{file_id}` | Obtenir heatmap | `file_id` (path) |
| GET | `/health` | Verifier sante API | - |

### 2.3 Format des Reponses

#### Reponse Upload Image
```json
{
  "status": "success",
  "file_id": "abc123-def456-...",
  "filename": "test.jpg",
  "file_type": "image",
  "file_size": 1024000
}
```

#### Reponse Analyse Image
```json
{
  "file_id": "abc123-def456-...",
  "is_deepfake": true,
  "confidence": 0.92,
  "cnn_score": 0.95,
  "frequency_score": 0.88,
  "fusion_score": 0.92,
  "heatmap": "data:image/png;base64,...",
  "num_faces": 1,
  "processing_time_ms": 245
}
```

#### Reponse Analyse Video
```json
{
  "file_id": "abc123-def456-...",
  "is_deepfake": true,
  "confidence": 0.89,
  "cnn_score": 0.91,
  "frequency_score": 0.85,
  "frame_results": [
    {"frame_idx": 0, "is_deepfake": true, "confidence": 0.88, "cnn_score": 0.90, "frequency_score": 0.84},
    {"frame_idx": 1, "is_deepfake": true, "confidence": 0.87, "cnn_score": 0.89, "frequency_score": 0.83}
  ],
  "total_frames_analyzed": 32,
  "most_suspicious_frame": 15,
  "processing_time_ms": 3500
}
```

---

## 3. PIPELINE DE DETECTION (Coeur du Systeme)

### 3.1 Vue d'Ensemble du Traitement

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        PIPELINE DE DETECTION                                 │
│                                                                              │
│  ┌──────────┐      ┌──────────────┐      ┌──────────────────────────────┐  │
│  │  IMAGE   │─────▶│ PREPROCESSING │─────▶│      DETECTION BRANCHES      │  │
│  │ (Input)  │      │  (380x380)   │      │                              │  │
│  └──────────┘      └──────────────┘      │  ┌────────────────────────┐  │  │
│                           │               │  │    CNN BRANCH          │  │  │
│                           │               │  │  (EfficientNet-B4)     │──┼──┤
│                           ▼               │  │  Output: cnn_score     │  │  │
│                    ┌──────────────┐      │  └────────────────────────┘  │  │
│                    │FACE DETECTION│      │                              │  │
│                    │   (MTCNN)    │      │  ┌────────────────────────┐  │  │
│                    │  (Optional)  │      │  │  FREQUENCY BRANCH      │  │  │
│                    └──────────────┘      │  │  (DCT + FrequencyCNN)  │──┼──┤
│                                          │  │  Output: freq_score    │  │  │
│                                          │  └────────────────────────┘  │  │
│                                          └──────────────────────────────┘  │
│                                                         │                   │
│                                                         ▼                   │
│                                          ┌──────────────────────────────┐  │
│                                          │      FUSION MODULE           │  │
│                                          │  0.6 × CNN + 0.4 × Freq     │  │
│                                          │  Output: fusion_score       │  │
│                                          └──────────────┬───────────────┘  │
│                                                         │                   │
│                                                         ▼                   │
│                                          ┌──────────────────────────────┐  │
│                                          │       DECISION               │  │
│                                          │  if fusion_score > 0.5:     │  │
│                                          │     is_deepfake = True      │  │
│                                          └──────────────────────────────┘  │
│                                                         │                   │
│                                                         ▼                   │
│                                          ┌──────────────────────────────┐  │
│                                          │      GRADCAM HEATMAP         │  │
│                                          │  (Visualisation attention)   │  │
│                                          └──────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Etape 1: Preprocessing de l'Image

**Fichier:** `src/services/preprocessing.py`

```python
class ImagePreprocessor:
    def __init__(self, image_size=380):
        self.image_size = image_size
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        )
```

**Traitement:**
```
Image Entree (variable)
        │
        ▼
1. Chargement (PIL.Image.open ou numpy)
        │
        ▼
2. Conversion RGB (si grayscale ou RGBA)
        │
        ▼
3. Redimensionnement 380×380 (BILINEAR)
        │
        ▼
4. Conversion en Tensor PyTorch [3, 380, 380]
        │
        ▼
5. Normalisation ImageNet:
   tensor = (tensor - mean) / std
        │
        ▼
Sortie: Tensor [3, 380, 380] normalise
```

### 3.3 Etape 2: Detection de Visages (Optionnel)

**Fichier:** `src/models/face_detector.py`

**Architecture MTCNN:**
```
Image → P-Net → R-Net → O-Net → Faces + Landmarks
         │         │        │
    Detection  Refinement  Output
    grossiere    precis    final
```

**Configuration:**
```python
self.mtcnn = MTCNN(
    image_size=160,           # Taille sortie visage
    margin=20,                # Marge autour du visage
    min_face_size=20,         # Taille minimum detectee
    thresholds=[0.6, 0.7, 0.7],  # Seuils P/R/O-Net
    factor=0.709,             # Facteur d'echelle
    device=device
)
```

**Processus:**
```
Image Preprocessee [3, 380, 380]
        │
        ▼
Detection MTCNN
        │
        ├─── Si visage detecte:
        │    └─ Extraction du plus grand visage
        │    └─ Redimensionnement 380×380
        │    └─ Utiliser ce visage pour l'analyse
        │
        └─── Si pas de visage:
             └─ Utiliser l'image complete
```

### 3.4 Etape 3: Analyse CNN (Branche Spatiale)

**Fichier:** `src/models/cnn_detector.py`

**Architecture EfficientNet-B4:**
```
Input [B, 3, 380, 380]
        │
        ▼
┌───────────────────────────────────────┐
│        EfficientNet-B4 Backbone       │
│  (Pre-entraine sur ImageNet)          │
│                                       │
│  Stem → Blocks 1-7 → Conv Head        │
│                                       │
│  Output: features [B, 1792]           │
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│          Classification Head          │
│                                       │
│  Dropout(0.5)                         │
│       │                               │
│  Linear(1792 → 512)                   │
│       │                               │
│  BatchNorm1d(512) + ReLU              │
│       │                               │
│  Dropout(0.5)                         │
│       │                               │
│  Linear(512 → 256)                    │
│       │                               │
│  BatchNorm1d(256) + ReLU              │
│       │                               │
│  Dropout(0.25)                        │
│       │                               │
│  Linear(256 → 2)                      │
│       │                               │
│  Output: logits [B, 2]                │
└───────────────────────────────────────┘
        │
        ▼
Softmax → cnn_score = probs[0, 1]
```

**Code Forward:**
```python
def forward(self, x):
    # x: [batch, 3, 380, 380]
    features = self.backbone(x)    # [batch, 1792]
    logits = self.classifier(features)  # [batch, 2]
    return logits

# Calcul du score
cnn_logits = self.cnn_model(image_tensor)
cnn_probs = torch.softmax(cnn_logits, dim=1)
cnn_score = cnn_probs[0, 1].item()  # Probabilite "fake"
```

### 3.5 Etape 4: Analyse Frequentielle (Branche DCT)

**Fichier:** `src/models/frequency_analyzer.py`

**Pourquoi l'analyse frequentielle?**
Les GANs (Generative Adversarial Networks) creent des artefacts caracteristiques dans le domaine frequentiel:
- Upsampling artifacts
- Patterns de compression anormaux
- Frequences hautes anormales

**Processus DCT (Discrete Cosine Transform):**
```
Image [3, 380, 380]
        │
        ▼
Division en blocs 8×8 (style JPEG)
   47×47 = 2209 blocs par canal
        │
        ▼
Pour chaque bloc 8×8:
   DCT 2D → 64 coefficients
        │
        ▼
Ordre Zigzag (JPEG)
   ┌──────────────────┐
   │ DC → AC1 → AC2   │
   │  ↓    ↗    ↓    │
   │ AC3  AC4  AC5   │
   │  ...           │
   └──────────────────┘
        │
        ▼
Concatenation: 3 × 2209 × 64 = 424,128 features
```

**Architecture FrequencyCNN:**
```
DCT Features [B, 424128]
        │
        ├──────────────────────┐
        │                      │
        ▼                      ▼
┌─────────────────┐    ┌─────────────────┐
│ Feature Branch  │    │   Conv Branch   │
│                 │    │                 │
│ Linear→1024     │    │ Reshape [B,1,N] │
│ BatchNorm+ReLU  │    │ Conv1d(1→64)    │
│ Dropout(0.3)    │    │ BatchNorm+ReLU  │
│ Linear→512      │    │ MaxPool         │
│ BatchNorm+ReLU  │    │ Conv1d(64→128)  │
│ Dropout(0.3)    │    │ BatchNorm+ReLU  │
│                 │    │ MaxPool         │
│ Out: [B, 512]   │    │ Conv1d(128→256) │
│                 │    │ AdaptivePool(1) │
│                 │    │ Out: [B, 256]   │
└────────┬────────┘    └────────┬────────┘
         │                      │
         └──────────┬───────────┘
                    │
                    ▼
            Concat [B, 768]
                    │
                    ▼
            Linear(768→128)
            BatchNorm + ReLU
            Dropout(0.3)
            Linear(128→2)
                    │
                    ▼
            freq_logits [B, 2]
```

**Code:**
```python
# Extraction DCT
dct_features = self.dct_extractor.extract_frequency_features(
    image_tensor.squeeze(0).cpu()
)
dct_features = dct_features.unsqueeze(0).to(self.device)

# FrequencyCNN
freq_logits = self.freq_model(dct_features)
freq_probs = torch.softmax(freq_logits, dim=1)
freq_score = freq_probs[0, 1].item()
```

### 3.6 Etape 5: Module de Fusion

**Fichier:** `src/models/fusion_module.py`

**Methode par defaut: Weighted Average**
```
cnn_logits [B, 2]      freq_logits [B, 2]
        │                      │
        └──────────┬───────────┘
                   │
                   ▼
    fusion = 0.6 × cnn_logits + 0.4 × freq_logits
                   │
                   ▼
    fusion_score = softmax(fusion)[0, 1]
```

**Code:**
```python
class WeightedAverageFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_weight = nn.Parameter(torch.tensor(0.6))
        self.freq_weight = nn.Parameter(torch.tensor(0.4))

    def forward(self, cnn_logits, freq_logits):
        w_cnn = torch.abs(self.cnn_weight)
        w_freq = torch.abs(self.freq_weight)
        total = w_cnn + w_freq + 1e-8

        return (w_cnn/total) * cnn_logits + (w_freq/total) * freq_logits
```

### 3.7 Etape 6: Decision Finale

```python
# Seuil de decision
CONFIDENCE_THRESHOLD = 0.5

# Decision
is_deepfake = fusion_score > CONFIDENCE_THRESHOLD

# Confiance
if is_deepfake:
    confidence = fusion_score        # Ex: 0.85 → 85% confiance que c'est fake
else:
    confidence = 1 - fusion_score    # Ex: 0.30 → 70% confiance que c'est reel
```

### 3.8 Etape 7: Generation Heatmap (GradCAM)

**Fichier:** `src/models/gradcam.py`

**Principe GradCAM:**
Visualise les regions de l'image qui ont le plus influence la decision du CNN.

```
Image → CNN Forward Pass → Logits
                │
                ▼
         Backward Pass
         (Gradients de la classe cible)
                │
                ▼
         Couche cible (conv_head)
         Activations × Gradients moyens
                │
                ▼
         ReLU → Normalisation [0,1]
                │
                ▼
         Redimensionnement → 380×380
                │
                ▼
         Colormap JET (bleu→vert→jaune→rouge)
                │
                ▼
         Superposition sur image originale
                │
                ▼
         Encodage Base64 PNG
```

**Interpretation des couleurs:**
- **Bleu**: Region normale, peu d'attention
- **Vert**: Attention faible
- **Jaune**: Attention moyenne
- **Rouge**: Region suspecte, forte attention

---

## 4. CODE DETAILLE DU PIPELINE

### 4.1 Fonction Principale: detect_image()

**Fichier:** `src/services/detection_pipeline.py`

```python
def detect_image(
    self,
    image: Union[str, Path, np.ndarray, Image.Image],
    generate_heatmap: bool = True
) -> DetectionResult:
    """
    Detecte si une image est un deepfake.

    Args:
        image: Chemin, tableau numpy, ou image PIL
        generate_heatmap: Generer la visualisation GradCAM

    Returns:
        DetectionResult avec scores et heatmap optionnel
    """
    start_time = time.time()

    # ========== ETAPE 1: PREPROCESSING ==========
    pil_image = self.image_preprocessor.load_image(image)
    image_tensor = self.image_preprocessor.preprocess(pil_image)
    image_tensor = image_tensor.unsqueeze(0).to(self.device)
    # image_tensor: [1, 3, 380, 380]

    # ========== ETAPE 2: FACE DETECTION ==========
    num_faces = 0
    if self.face_detector is not None:
        try:
            faces, num_faces = self.face_detector.extract_faces_for_detection(
                pil_image, output_size=settings.IMAGE_SIZE
            )
            if faces is not None and len(faces) > 0:
                image_tensor = faces[0:1].to(self.device)
                num_faces = len(faces)
        except Exception as e:
            print(f"Face detection failed: {e}")
            num_faces = 0

    # ========== ETAPE 3: CNN PREDICTION ==========
    with torch.no_grad():
        cnn_logits = self.cnn_model(image_tensor)
        cnn_probs = torch.softmax(cnn_logits, dim=1)
        cnn_score = cnn_probs[0, 1].item()  # Probabilite "fake"

    # ========== ETAPE 4: FREQUENCY PREDICTION ==========
    freq_score = 0.5
    freq_logits = None
    if self.use_frequency and self.freq_model is not None:
        try:
            # Extraction DCT
            dct_features = self.dct_extractor.extract_frequency_features(
                image_tensor.squeeze(0).cpu()
            )
            dct_features = dct_features.unsqueeze(0).to(self.device)

            with torch.no_grad():
                freq_logits = self.freq_model(dct_features)
                freq_probs = torch.softmax(freq_logits, dim=1)
                freq_score = freq_probs[0, 1].item()
        except Exception as e:
            print(f"Frequency analysis failed: {e}")
            freq_score = cnn_score  # Fallback
            freq_logits = None

    # ========== ETAPE 5: FUSION ==========
    if self.fusion_module is not None and self.use_frequency and freq_logits is not None:
        with torch.no_grad():
            fused_logits = self.fusion_module(cnn_logits, freq_logits)
            fused_probs = torch.softmax(fused_logits, dim=1)
            fusion_score = fused_probs[0, 1].item()
    else:
        fusion_score = cnn_score  # Fallback si pas de fusion

    # ========== ETAPE 6: DECISION ==========
    is_deepfake = fusion_score > settings.CONFIDENCE_THRESHOLD
    confidence = fusion_score if is_deepfake else (1 - fusion_score)

    # ========== ETAPE 7: HEATMAP ==========
    heatmap_base64 = None
    if generate_heatmap and self.use_heatmap and self.explainer is not None:
        try:
            heatmap_base64, _ = self.explainer.explain_to_base64(
                image_tensor,
                original_image=pil_image,
                target_class=1 if is_deepfake else 0
            )
        except Exception as e:
            print(f"Heatmap generation failed: {e}")

    # ========== RESULTAT ==========
    processing_time_ms = int((time.time() - start_time) * 1000)

    return DetectionResult(
        is_deepfake=is_deepfake,
        confidence=confidence,
        cnn_score=cnn_score,
        frequency_score=freq_score,
        fusion_score=fusion_score,
        heatmap_base64=heatmap_base64,
        num_faces=num_faces,
        processing_time_ms=processing_time_ms
    )
```

---

## 5. CONFIGURATION

### 5.1 Parametres Principaux

**Fichier:** `src/core/config.py`

| Parametre | Valeur | Description |
|-----------|--------|-------------|
| IMAGE_SIZE | 380 | Taille d'entree pour tous les modeles |
| CONFIDENCE_THRESHOLD | 0.5 | Seuil de decision fake/real |
| VIDEO_SAMPLE_FRAMES | 32 | Frames extraites par video |
| MAX_IMAGE_SIZE | 50 MB | Limite upload image |
| MAX_VIDEO_SIZE | 500 MB | Limite upload video |
| IMAGENET_MEAN | [0.485, 0.456, 0.406] | Moyenne normalisation |
| IMAGENET_STD | [0.229, 0.224, 0.225] | Ecart-type normalisation |

### 5.2 Chemins des Checkpoints

```python
CNN_MODEL_PATH = "checkpoints/cnn_detector_best.pth"
FREQUENCY_MODEL_PATH = "checkpoints/frequency_detector_best.pth"
FUSION_MODEL_PATH = "checkpoints/fusion_module_best.pth"
```

---

## 6. ENTRAINEMENT

### 6.1 Structure Dataset Attendue

```
data/
├── train/
│   ├── real/     # Images authentiques
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── fake/     # Images deepfake
│       ├── img001.jpg
│       ├── img002.jpg
│       └── ...
├── val/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

### 6.2 Commandes d'Entrainement

```bash
# 1. Entrainer CNN
python -m src.training.train_cnn \
    --data_dir ./data \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-4 \
    --checkpoint_dir checkpoints \
    --experiment_name cnn_detector

# 2. Entrainer Frequency
python -m src.training.train_frequency \
    --data_dir ./data \
    --epochs 30 \
    --batch_size 64 \
    --lr 1e-3 \
    --checkpoint_dir checkpoints

# 3. Entrainer Fusion
python -m src.training.train_fusion \
    --data_dir ./data \
    --cnn_checkpoint checkpoints/cnn_detector_best.pth \
    --freq_checkpoint checkpoints/frequency_detector_best.pth \
    --fusion_method learned \
    --epochs 20
```

---

## 7. RESUME DES DIMENSIONS

| Etape | Entree | Sortie |
|-------|--------|--------|
| Image brute | Variable | PIL Image |
| Preprocessing | PIL Image | Tensor [1, 3, 380, 380] |
| Face Detection | [1, 3, 380, 380] | [1, 3, 380, 380] (visage ou image) |
| CNN Backbone | [1, 3, 380, 380] | Features [1, 1792] |
| CNN Classifier | [1, 1792] | Logits [1, 2] |
| DCT Extraction | [3, 380, 380] | Features [1, 424128] |
| FrequencyCNN | [1, 424128] | Logits [1, 2] |
| Fusion | 2× [1, 2] | Logits [1, 2] |
| Softmax | [1, 2] | Probs [1, 2] |
| Decision | Prob[1] | Bool + Float |
| GradCAM | [1, 3, 380, 380] | Heatmap [380, 380] |

---

## 8. DIAGRAMME DE SEQUENCE COMPLET

```
┌────────┐          ┌────────┐          ┌──────────┐          ┌──────────────┐
│  User  │          │Frontend│          │ Backend  │          │ ML Pipeline  │
└────┬───┘          └────┬───┘          └────┬─────┘          └──────┬───────┘
     │                   │                   │                       │
     │  Select Image     │                   │                       │
     │──────────────────▶│                   │                       │
     │                   │                   │                       │
     │  Click Analyze    │                   │                       │
     │──────────────────▶│                   │                       │
     │                   │                   │                       │
     │                   │  POST /upload     │                       │
     │                   │──────────────────▶│                       │
     │                   │                   │                       │
     │                   │  {file_id}        │                       │
     │                   │◀──────────────────│                       │
     │                   │                   │                       │
     │                   │  POST /analyze    │                       │
     │                   │──────────────────▶│                       │
     │                   │                   │                       │
     │                   │                   │  Load Image           │
     │                   │                   │──────────────────────▶│
     │                   │                   │                       │
     │                   │                   │  Preprocess (380×380) │
     │                   │                   │──────────────────────▶│
     │                   │                   │                       │
     │                   │                   │  Face Detection       │
     │                   │                   │──────────────────────▶│
     │                   │                   │                       │
     │                   │                   │  CNN Analysis         │
     │                   │                   │──────────────────────▶│
     │                   │                   │  cnn_score            │
     │                   │                   │◀──────────────────────│
     │                   │                   │                       │
     │                   │                   │  Frequency Analysis   │
     │                   │                   │──────────────────────▶│
     │                   │                   │  freq_score           │
     │                   │                   │◀──────────────────────│
     │                   │                   │                       │
     │                   │                   │  Fusion               │
     │                   │                   │──────────────────────▶│
     │                   │                   │  fusion_score         │
     │                   │                   │◀──────────────────────│
     │                   │                   │                       │
     │                   │                   │  GradCAM Heatmap      │
     │                   │                   │──────────────────────▶│
     │                   │                   │  heatmap_base64       │
     │                   │                   │◀──────────────────────│
     │                   │                   │                       │
     │                   │  {results}        │                       │
     │                   │◀──────────────────│                       │
     │                   │                   │                       │
     │  Display Results  │                   │                       │
     │◀──────────────────│                   │                       │
     │                   │                   │                       │
```
