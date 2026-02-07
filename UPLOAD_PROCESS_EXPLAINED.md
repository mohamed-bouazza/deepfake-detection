# 🔄 Processus d'Upload et d'Analyse d'Image - Documentation Détaillée

Ce document explique en détail le processus complet depuis le téléchargement d'une image jusqu'à l'obtention des résultats de détection de deepfake, en passant par chaque outil et fonction impliquée.

---

## 📋 Table des Matières

1. [Vue d'Ensemble du Processus](#1-vue-densemble-du-processus)
2. [Étape 1 : Upload de l'Image](#2-étape-1--upload-de-limage)
3. [Étape 2 : Déclenchement de l'Analyse](#3-étape-2--déclenchement-de-lanalyse)
4. [Étape 3 : Pipeline de Détection](#4-étape-3--pipeline-de-détection)
5. [Étape 4 : Prétraitement de l'Image](#5-étape-4--prétraitement-de-limage)
6. [Étape 5 : Détection de Visages (MTCNN)](#6-étape-5--détection-de-visages-mtcnn)
7. [Étape 6 : Analyse CNN (EfficientNet-B4)](#7-étape-6--analyse-cnn-efficientnet-b4)
8. [Étape 7 : Analyse Fréquentielle (DCT)](#8-étape-7--analyse-fréquentielle-dct)
9. [Étape 8 : Fusion des Prédictions](#9-étape-8--fusion-des-prédictions)
10. [Étape 9 : Génération de Heatmap (GradCAM)](#10-étape-9--génération-de-heatmap-gradcam)
11. [Étape 10 : Retour de la Réponse](#11-étape-10--retour-de-la-réponse)
12. [Diagramme de Flux Complet](#12-diagramme-de-flux-complet)

---

## 1. Vue d'Ensemble du Processus

Le système de détection de deepfake suit un pipeline en plusieurs étapes :

```
┌─────────────┐     ┌──────────────┐     ┌────────────────┐     ┌─────────────┐
│   UPLOAD    │ --> │ PRÉTRAITEMENT │ --> │   DÉTECTION    │ --> │   FUSION    │
│  du fichier │     │   de l'image  │     │ (CNN + Fréq.)  │     │  + Heatmap  │
└─────────────┘     └──────────────┘     └────────────────┘     └─────────────┘
```

**Durée typique** : 200-800 ms selon la puissance GPU/CPU

---

## 2. Étape 1 : Upload de l'Image

### Fichier : `src/api/v1/upload/router.py`

### Fonction : `upload_image(file: UploadFile)`

Cette fonction reçoit l'image envoyée par l'utilisateur via une requête HTTP POST.

```python
@router.post("/image", response_model=UploadResponse)
async def upload_image(file: UploadFile = File(...)):
```

### Processus détaillé :

#### 1.1 Validation du Type de Fichier
```python
is_valid, error_msg = upload_service.validate_image(file)
if not is_valid:
    raise HTTPException(status_code=400, detail=error_msg)
```

**Extensions autorisées** : `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

**Exemple** :
- ✅ `photo.jpg` → Valide
- ✅ `image.png` → Valide  
- ❌ `document.pdf` → Erreur 400: "Invalid image format"

#### 1.2 Vérification de la Taille
```python
file.file.seek(0, 2)  # Aller à la fin du fichier
file_size = file.file.tell()  # Obtenir la position = taille
file.file.seek(0)  # Revenir au début

if file_size > settings.MAX_IMAGE_SIZE:  # 50 MB
    raise HTTPException(status_code=413, detail="File too large")
```

**Limite** : 50 MB maximum

**Exemple** :
- ✅ Image de 2 MB → Acceptée
- ❌ Image de 75 MB → Erreur 413: "File too large. Maximum size is 50MB"

#### 1.3 Sauvegarde du Fichier

### Fichier : `src/api/v1/upload/service.py`

### Fonction : `save_file(file, file_type)`

```python
async def save_file(self, file: UploadFile, file_type: str):
    # Générer un identifiant unique
    file_id = str(uuid.uuid4())  # Ex: "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
    
    # Construire le chemin
    ext = Path(file.filename).suffix.lower()  # Ex: ".jpg"
    file_path = self.upload_dir / f"{file_id}{ext}"
    
    # Sauvegarder par chunks de 1 MB
    async with aiofiles.open(file_path, 'wb') as f:
        while True:
            chunk = await file.read(1024 * 1024)  # Lire 1 MB
            if not chunk:
                break
            await f.write(chunk)
```

**Exemple concret** :
```
Entrée : photo_vacances.jpg (3.5 MB)
Sortie : 
  - file_id: "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
  - file_path: "src/uploads/a1b2c3d4-e5f6-7890-abcd-ef1234567890.jpg"
  - file_size: 3670016 bytes
```

### Réponse renvoyée :
```json
{
    "status": "success",
    "file_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "filename": "photo_vacances.jpg",
    "file_type": "image",
    "file_size": 3670016
}
```

---

## 3. Étape 2 : Déclenchement de l'Analyse

### Fichier : `src/api/v1/analysis/router.py`

### Fonction : `analyze_image(file_id, generate_heatmap, detector)`

Le frontend envoie une requête POST avec le `file_id` reçu précédemment.

```python
@router.post("/image/{file_id}")
async def analyze_image(
    file_id: str,
    generate_heatmap: bool = Query(True),
    detector: DeepfakeDetector = Depends(get_detector_instance)
):
    # 1. Trouver le fichier
    file_path = upload_service.get_file_path(file_id)
    if file_path is None:
        raise HTTPException(status_code=404, detail="File not found")
    
    # 2. Exécuter la détection dans un thread séparé
    result = await asyncio.to_thread(
        detector.detect_image,
        str(file_path),
        generate_heatmap
    )
```

**Pourquoi `asyncio.to_thread`?**  
Les calculs de deep learning sont bloquants (synchrones). En les exécutant dans un thread séparé, le serveur reste réactif pour d'autres requêtes.

---

## 4. Étape 3 : Pipeline de Détection

### Fichier : `src/services/detection_pipeline.py`

### Classe : `DeepfakeDetector`

C'est le cœur du système. Cette classe orchestre tous les modèles et étapes.

```python
class DeepfakeDetector:
    def __init__(self, ...):
        # Initialiser les composants
        self.image_preprocessor = ImagePreprocessor(image_size=380)
        self.face_detector = FaceDetector(...)
        self.cnn_model = create_cnn_detector(...)  # EfficientNet-B4
        self.dct_extractor = DCTExtractor()        # Analyse fréquentielle
        self.freq_model = FrequencyCNN(...)        # Classificateur fréquentiel
        self.fusion_module = FusionModule(...)     # Fusion des scores
        self.explainer = DeepfakeExplainer(...)    # GradCAM pour heatmaps
```

### Fonction principale : `detect_image(image, generate_heatmap)`

```python
def detect_image(self, image, generate_heatmap=True) -> DetectionResult:
    start_time = time.time()
    
    # 1. Charger et prétraiter l'image
    pil_image = self.image_preprocessor.load_image(image)
    image_tensor = self.image_preprocessor.preprocess(pil_image)
    image_tensor = image_tensor.unsqueeze(0).to(self.device)  # [1, 3, 380, 380]
    
    # 2. Détection de visages (optionnel)
    # 3. Prédiction CNN
    # 4. Analyse fréquentielle
    # 5. Fusion des scores
    # 6. Génération heatmap
    
    processing_time_ms = int((time.time() - start_time) * 1000)
    return DetectionResult(...)
```

---

## 5. Étape 4 : Prétraitement de l'Image

### Fichier : `src/services/preprocessing.py`

### Classe : `ImagePreprocessor`

Transforme l'image brute en tenseur normalisé prêt pour le modèle.

```python
class ImagePreprocessor:
    def __init__(self, image_size=380, mean=(0.485, 0.456, 0.406), 
                 std=(0.229, 0.224, 0.225)):
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Redimensionner
            transforms.ToTensor(),                          # Convertir en tenseur
            transforms.Normalize(mean=mean, std=std)        # Normaliser ImageNet
        ])
```

### Processus étape par étape :

#### 5.1 Chargement de l'Image

```python
def load_image(self, source):
    if isinstance(source, (str, Path)):
        return Image.open(source).convert('RGB')
```

**Exemple** :
```
Entrée  : "uploads/abc123.jpg"
Sortie  : Image PIL de taille 1920x1080 en RGB
```

#### 5.2 Transformations

| Étape | Transformation | Avant | Après |
|-------|----------------|-------|-------|
| 1 | Resize | 1920×1080 | 380×380 |
| 2 | ToTensor | Pixels [0-255] | Tenseur [0.0-1.0] |
| 3 | Normalize | Tenseur brut | Tenseur normalisé |

**Normalisation ImageNet** (valeurs standard pour modèles pré-entraînés) :
```python
# Pour chaque canal (R, G, B):
pixel_normalisé = (pixel - mean) / std

# Exemple pour un pixel rouge (R=200, G=100, B=50):
R_norm = (200/255 - 0.485) / 0.229 = (0.784 - 0.485) / 0.229 = 1.31
G_norm = (100/255 - 0.456) / 0.224 = (0.392 - 0.456) / 0.224 = -0.29
B_norm = (50/255 - 0.406) / 0.225 = (0.196 - 0.406) / 0.225 = -0.93
```

**Sortie finale** : Tenseur de forme `[1, 3, 380, 380]`
- `1` = batch size
- `3` = canaux RGB
- `380×380` = dimensions de l'image

---

## 6. Étape 5 : Détection de Visages (MTCNN)

### Fichier : `src/models/face_detector.py`

### Classe : `FaceDetector`

MTCNN (Multi-task Cascaded Convolutional Networks) détecte les visages dans l'image.

```python
class FaceDetector:
    def __init__(self, image_size=160, margin=20, min_face_size=20):
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,              # Marge autour du visage
            min_face_size=min_face_size, # Taille min de visage à détecter
            keep_all=True               # Garder tous les visages
        )
```

### Fonction : `extract_faces_for_detection(image, output_size=380)`

```python
def extract_faces_for_detection(self, image, output_size=380):
    # 1. Détecter les bounding boxes des visages
    boxes, probs, _ = self.mtcnn.detect(img, landmarks=True)
    
    if boxes is None:
        return None, 0  # Aucun visage détecté
    
    # 2. Découper et redimensionner chaque visage
    faces = []
    for box in boxes:
        face = self.crop_face(img, box, output_size)
        face_tensor = self._to_tensor_normalized(face)
        faces.append(face_tensor)
    
    return torch.stack(faces), len(faces)
```

### Exemple concret :

```
Entrée : Image 1920×1080 avec 2 personnes

Détection MTCNN:
  - Visage 1 : box = [450, 200, 650, 450], prob = 0.9987
  - Visage 2 : box = [1100, 180, 1300, 430], prob = 0.9856

Sortie :
  - faces_tensor : [2, 3, 380, 380]  # 2 visages normalisés
  - num_faces : 2
```

### Pourquoi détecter les visages?

| Sans détection de visage | Avec détection de visage |
|--------------------------|--------------------------|
| Analyse l'image entière | Focus sur le visage uniquement |
| Bruit du fond inclus | Ignore le contexte non pertinent |
| Moins précis | Plus précis pour les deepfakes faciaux |

---

## 7. Étape 6 : Analyse CNN (EfficientNet-B4)

### Fichier : `src/models/cnn_detector.py`

### Classe : `DeepfakeCNN`

EfficientNet-B4 est un réseau de neurones convolutionnel optimisé pour la classification d'images.

### Architecture :

```
┌─────────────────────────────────────────────────────────────┐
│                    EfficientNet-B4 Backbone                  │
│  ┌─────────┐   ┌─────────┐   ┌─────────┐       ┌─────────┐  │
│  │ Stem    │-->│ Block1  │-->│ Block2  │-->...->│ Block7  │  │
│  │ Conv    │   │(MBConv) │   │(MBConv) │       │(MBConv) │  │
│  └─────────┘   └─────────┘   └─────────┘       └─────────┘  │
│                                                      │       │
│                                                      v       │
│                                    Features [batch, 1792]    │
└──────────────────────────────────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────┐
│                      Custom Classifier Head                  │
│  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐      │
│  │Dropout  │-->│ Linear  │-->│ Linear  │-->│ Linear  │      │
│  │ (0.5)   │   │1792→512 │   │ 512→256 │   │ 256→2   │      │
│  └─────────┘   └─────────┘   └─────────┘   └─────────┘      │
│                                                   │          │
│                                                   v          │
│                                      Logits [batch, 2]       │
│                                      [score_real, score_fake]│
└─────────────────────────────────────────────────────────────┘
```

### Fonction : `forward(x)`

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: [batch, 3, 380, 380]
    
    # Extraire les features via le backbone
    features = self.backbone(x)  # [batch, 1792]
    
    # Classifier
    logits = self.classifier(features)  # [batch, 2]
    
    return logits
```

### Exemple de calcul :

```python
# Entrée
image_tensor = [1, 3, 380, 380]  # 1 image, 3 canaux, 380×380 pixels

# Sortie du backbone
features = [1, 1792]  # 1792 caractéristiques extraites

# Sortie du classifier
logits = [[-2.3, 1.8]]  # Score brut: -2.3 pour REAL, 1.8 pour FAKE

# Application softmax pour obtenir probabilités
probs = softmax(logits) = [[0.017, 0.983]]
# → 1.7% chance REAL, 98.3% chance FAKE

cnn_score = probs[0, 1] = 0.983  # Score "fake" = 98.3%
```

### Pourquoi EfficientNet-B4?

| Propriété | Valeur |
|-----------|--------|
| Paramètres | ~19 millions |
| Taille d'entrée | 380×380 |
| Précision ImageNet | 83.0% Top-1 |
| Compromis | Excellent rapport précision/vitesse |

---

## 8. Étape 7 : Analyse Fréquentielle (DCT)

### Fichier : `src/models/frequency_analyzer.py`

### Classe : `DCTExtractor`

La DCT (Discrete Cosine Transform) révèle les artefacts invisibles dans l'espace fréquentiel.

### Pourquoi l'analyse fréquentielle?

```
Image spatiale (pixels)          Image fréquentielle (DCT)
┌─────────────────────┐         ┌─────────────────────┐
│                     │         │ ● ● ○ ○ ○ ○ ○ ○     │ ← Basses fréquences
│   Photo normale     │   DCT   │ ● ○ ○ ○ ○ ○ ○ ○     │   (formes générales)
│                     │  ───>   │ ○ ○ ○ ○ ○ ○ ○ ○     │
│                     │         │ ○ ○ ○ △ △ ○ ○ ○     │ ← Hautes fréquences
│                     │         │ ○ ○ ○ △ △ ○ ○ ○     │   (détails, artefacts GAN)
└─────────────────────┘         └─────────────────────┘
                                    △ = Anomalies détectées
```

Les GANs génèrent des patterns anormaux dans les hautes fréquences!

### Processus de la DCT :

#### 8.1 Division en Blocs 8×8

```python
def compute_block_dct(self, image):
    # Diviser l'image en blocs 8×8 (comme JPEG)
    # Image 380×380 → 47×47 = 2209 blocs par canal
    num_blocks_h = 380 // 8  # = 47
    num_blocks_w = 380 // 8  # = 47
```

**Exemple visuel** :
```
Image 380×380                    Blocs 8×8
┌────────────────────┐          ┌─┬─┬─┬─┬─┬─...─┐
│                    │    →     ├─┼─┼─┼─┼─┼─...─┤
│                    │          ├─┼─┼─┼─┼─┼─...─┤
│                    │          ├─┼─┼─┼─┼─┼─...─┤
│                    │          │ . . . . . . . │
└────────────────────┘          └─┴─┴─┴─┴─┴─...─┘
                                 47×47 blocs = 2209 blocs
```

#### 8.2 Calcul DCT 2D sur Chaque Bloc

```python
def compute_dct_2d(self, block):
    # DCT-II normalisée (même que JPEG)
    return dct(dct(block.T, norm='ortho').T, norm='ortho')
```

**Exemple pour un bloc 8×8** :
```
Bloc original (pixels 0-255):     Coefficients DCT:
┌─────────────────────────┐       ┌─────────────────────────┐
│ 52  55  61  66  70  61  │       │ 410  -9  -14   5   2   │ ← DC + basses freq
│ 62  59  55  90  109 85  │       │ -17  12    3  -2   1   │
│ 83  71  71  68  73  79  │  DCT  │  -3   4    1   1   0   │
│ 87  79  62  68  65  76  │  ──>  │   1  -2    1   0   0   │
│ 96  87  71  71  68  65  │       │   0   1    0   0   0   │
│ ...                     │       │   0   0    0   0   0   │
└─────────────────────────┘       └─────────────────────────┘
                                   ↑
                                   DC = composante continue (luminosité moyenne)
```

#### 8.3 Extraction en Ordre Zigzag

```python
def _zigzag_flatten(self, block):
    # Parcours zigzag (de faible à haute fréquence)
    # Comme JPEG le fait
```

```
Ordre zigzag sur matrice 8×8:
┌───┬───┬───┬───┬───┬───┬───┬───┐
│ 0 │ 1 │ 5 │ 6 │14 │15 │27 │28 │
├───┼───┼───┼───┼───┼───┼───┼───┤
│ 2 │ 4 │ 7 │13 │16 │26 │29 │42 │
├───┼───┼───┼───┼───┼───┼───┼───┤
│ 3 │ 8 │12 │17 │25 │30 │41 │43 │
├───┼───┼───┼───┼───┼───┼───┼───┤
│ 9 │11 │18 │24 │31 │40 │44 │53 │
├───┼───┼───┼───┼───┼───┼───┼───┤
│10 │19 │23 │32 │39 │45 │52 │54 │
├───┼───┼───┼───┼───┼───┼───┼───┤
│20 │22 │33 │38 │46 │51 │55 │60 │
├───┼───┼───┼───┼───┼───┼───┼───┤
│21 │34 │37 │47 │50 │56 │59 │61 │
├───┼───┼───┼───┼───┼───┼───┼───┤
│35 │36 │48 │49 │57 │58 │62 │63 │
└───┴───┴───┴───┴───┴───┴───┴───┘
       DC → → → → → → → → → → → AC haute fréquence
```

### Classe : `FrequencyCNN`

Réseau de neurones pour classifier les features DCT.

```python
class FrequencyCNN(nn.Module):
    def __init__(self, input_dim=2048, num_classes=2):
        # Couches de transformation
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU()
        )
        
        # CNN 1D pour détecter les patterns
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Classificateur final
        self.classifier = nn.Sequential(
            nn.Linear(256 + 512, 128),
            nn.ReLU(),
            nn.Linear(128, 2)  # 2 classes: real/fake
        )
```

### Exemple de calcul complet :

```
Image 380×380×3 (RGB)
        │
        v
Extraction DCT par blocs 8×8
        │
        v
3 canaux × 47×47 blocs × 64 coefficients
= 3 × 2209 × 64 = 424,128 valeurs
        │
        v (aplatissement)
Vecteur [424,128]
        │
        v (FrequencyCNN)
Logits [−1.2, 0.8]
        │
        v (softmax)
Probs [0.12, 0.88]

freq_score = 0.88  # 88% chance d'être fake
```

---

## 9. Étape 8 : Fusion des Prédictions

### Fichier : `src/models/fusion_module.py`

### Classe : `FusionModule`

Combine les prédictions du CNN (spatial) et de l'analyse fréquentielle.

### Méthode par défaut : `weighted_average`

```python
def _weighted_average_fusion(self, cnn_logits, freq_logits):
    # Poids par défaut: 60% CNN, 40% Fréquence
    total_weight = self.cnn_weight.abs() + self.freq_weight.abs()
    w_cnn = self.cnn_weight.abs() / total_weight   # ≈ 0.6
    w_freq = self.freq_weight.abs() / total_weight  # ≈ 0.4
    
    return w_cnn * cnn_logits + w_freq * freq_logits
```

### Méthodes de fusion disponibles :

| Méthode | Description | Formule |
|---------|-------------|---------|
| `weighted_average` | Moyenne pondérée | `0.6×CNN + 0.4×Freq` |
| `learned` | Attention apprise | Poids calculés par un petit réseau |
| `confidence` | Pondération par confiance | Le modèle le plus "sûr" pèse plus |

### Exemple de calcul :

```python
# Entrées (logits bruts)
cnn_logits = [-2.3, 1.8]     # CNN dit FAKE
freq_logits = [-0.5, 0.9]    # Fréquence dit FAKE aussi

# Fusion weighted_average
fused_logits = 0.6 × [-2.3, 1.8] + 0.4 × [-0.5, 0.9]
             = [-1.38, 1.08] + [-0.2, 0.36]
             = [-1.58, 1.44]

# Softmax sur le résultat
fused_probs = softmax([-1.58, 1.44])
            = [0.047, 0.953]

fusion_score = 0.953  # 95.3% de chance d'être FAKE
```

### Décision Finale

```python
is_deepfake = fusion_score > settings.CONFIDENCE_THRESHOLD  # > 0.5
confidence = fusion_score if is_deepfake else (1 - fusion_score)
```

**Exemple** :
```
fusion_score = 0.953
threshold = 0.5

is_deepfake = (0.953 > 0.5) = True  ✓
confidence = 0.953 = 95.3%
```

---

## 10. Étape 9 : Génération de Heatmap (GradCAM)

### Fichier : `src/models/gradcam.py`

### Classe : `DeepfakeExplainer`

GradCAM génère une carte de chaleur montrant les zones qui ont influencé la décision du modèle.

### Principe :

```
                Backpropagation
 ┌─────────┐    des gradients     ┌─────────────┐
 │  Image  │ ──────────────────> │  Gradients  │
 │ entrée  │                      │ par rapport │
 └────┬────┘                      │  à la classe│
      │                           └──────┬──────┘
      │                                  │
      v                                  v
 ┌─────────────┐                 ┌──────────────┐
 │ Feature Maps│  × (pondérés)   │ Poids moyens │
 │   d'une     │ <────────────── │  (Global     │
 │   couche    │                 │  Avg Pool)   │
 └──────┬──────┘                 └──────────────┘
        │
        v
 ┌──────────────────┐
 │   Heatmap finale │
 │  (zones chaudes  │
 │   = manipulées)  │
 └──────────────────┘
```

### Fonction : `generate_heatmap(image, target_class)`

```python
def generate_heatmap(self, image, target_class=None):
    # 1. Préparation du tenseur d'entrée
    input_tensor = self._prepare_input(image)
    
    # 2. Si pas de classe cible, utiliser la prédiction
    if target_class is None:
        with torch.no_grad():
            output = self.model(input_tensor)
            target_class = output.argmax(dim=1).item()
    
    # 3. Génération GradCAM
    grayscale_cam = self.cam(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(target_class)],
        eigen_smooth=True  # Lissage pour meilleure visualisation
    )
    
    return grayscale_cam[0]  # Heatmap [H, W] normalisée [0,1]
```

### Superposition sur l'image :

```python
def overlay_heatmap(self, image, heatmap, alpha=0.5):
    # Créer la visualisation colorée
    visualization = show_cam_on_image(
        img=image,              # Image originale [0,1]
        mask=heatmap,           # Heatmap [0,1]
        use_rgb=True,
        image_weight=0.5        # 50% image, 50% heatmap
    )
    return visualization  # Image RGB avec heatmap superposée
```

### Encodage en Base64 :

```python
def explain_to_base64(self, image, original_image, target_class):
    heatmap, visualization, info = self.explain(...)
    
    # Convertir en base64 pour envoi HTTP
    img_pil = Image.fromarray(visualization)
    buffer = BytesIO()
    img_pil.save(buffer, format='PNG')
    base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    return f"data:image/png;base64,{base64_str}", info
```

### Exemple de résultat :

```
Image originale        +        Heatmap GradCAM
┌─────────────────┐           ┌─────────────────┐
│                 │           │   ░░░░░░░░░░░   │
│    Visage       │    ──>    │   ░░████░░░░   │  ← Zones manipulées
│                 │           │   ░░████░░░░   │    en rouge
│                 │           │   ░░░░░░░░░░   │
└─────────────────┘           └─────────────────┘

Sortie : "data:image/png;base64,iVBORw0KGgoAAAANSU..."
```

---

## 11. Étape 10 : Retour de la Réponse

### Structure `DetectionResult`

```python
@dataclass
class DetectionResult:
    is_deepfake: bool         # Verdict final
    confidence: float         # Confiance dans la décision
    cnn_score: float          # Score CNN (0-1)
    frequency_score: float    # Score fréquentiel (0-1)
    fusion_score: float       # Score fusionné (0-1)
    heatmap_base64: str       # Heatmap encodée en base64
    num_faces: int            # Nombre de visages détectés
    processing_time_ms: int   # Temps de traitement
```

### Réponse JSON finale :

```json
{
    "file_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "is_deepfake": true,
    "confidence": 0.953,
    "cnn_score": 0.983,
    "frequency_score": 0.88,
    "fusion_score": 0.953,
    "heatmap": "data:image/png;base64,iVBORw0KGgoAAAANSU...",
    "num_faces": 1,
    "processing_time_ms": 342
}
```

---

## 12. Diagramme de Flux Complet

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant F as Frontend
    participant API as FastAPI Backend
    participant UP as Upload Service
    participant DET as DeepfakeDetector
    participant PRE as ImagePreprocessor
    participant FACE as FaceDetector
    participant CNN as EfficientNet-B4
    participant DCT as DCTExtractor
    participant FREQ as FrequencyCNN
    participant FUS as FusionModule
    participant CAM as GradCAM

    U->>F: Sélectionne une image
    F->>API: POST /api/v1/upload/image
    API->>UP: validate_image() + save_file()
    UP-->>API: file_id, file_path
    API-->>F: {"file_id": "abc123", "status": "success"}
    
    U->>F: Clique "Analyser"
    F->>API: POST /api/v1/analyze/image/abc123
    
    API->>DET: detect_image(file_path)
    
    rect rgb(230, 245, 255)
        Note over DET,PRE: Phase 1: Prétraitement
        DET->>PRE: load_image() + preprocess()
        PRE-->>DET: tensor [1, 3, 380, 380]
    end
    
    rect rgb(255, 245, 230)
        Note over DET,FACE: Phase 2: Détection Visage
        DET->>FACE: extract_faces_for_detection()
        FACE-->>DET: face_tensor, num_faces
    end
    
    rect rgb(230, 255, 230)
        Note over DET,FREQ: Phase 3: Analyses Parallèles
        DET->>CNN: forward(image_tensor)
        CNN-->>DET: cnn_logits, cnn_score=0.983
        
        DET->>DCT: extract_frequency_features()
        DCT-->>DET: dct_features
        DET->>FREQ: forward(dct_features)
        FREQ-->>DET: freq_logits, freq_score=0.88
    end
    
    rect rgb(255, 230, 255)
        Note over DET,FUS: Phase 4: Fusion
        DET->>FUS: forward(cnn_logits, freq_logits)
        FUS-->>DET: fusion_score=0.953
    end
    
    rect rgb(255, 245, 230)
        Note over DET,CAM: Phase 5: Explication
        DET->>CAM: explain_to_base64()
        CAM-->>DET: heatmap_base64
    end
    
    DET-->>API: DetectionResult
    API-->>F: JSON Response
    F-->>U: Affiche verdict + heatmap
```

---

## 📊 Récapitulatif des Composants

| Composant | Fichier | Fonction Principale | Entrée | Sortie |
|-----------|---------|---------------------|--------|--------|
| **Upload Router** | `api/v1/upload/router.py` | `upload_image()` | UploadFile | file_id |
| **Upload Service** | `api/v1/upload/service.py` | `save_file()` | File, type | path, size |
| **Analysis Router** | `api/v1/analysis/router.py` | `analyze_image()` | file_id | AnalysisResponse |
| **Detection Pipeline** | `services/detection_pipeline.py` | `detect_image()` | image | DetectionResult |
| **Preprocessor** | `services/preprocessing.py` | `preprocess()` | PIL Image | Tensor [1,3,380,380] |
| **Face Detector** | `models/face_detector.py` | `extract_faces()` | Image | Face tensors |
| **CNN Detector** | `models/cnn_detector.py` | `forward()` | Image tensor | Logits [B,2] |
| **DCT Extractor** | `models/frequency_analyzer.py` | `extract_frequency_features()` | Image | DCT features |
| **Frequency CNN** | `models/frequency_analyzer.py` | `forward()` | DCT features | Logits [B,2] |
| **Fusion Module** | `models/fusion_module.py` | `forward()` | 2× Logits | Fused logits |
| **GradCAM** | `models/gradcam.py` | `explain_to_base64()` | Image tensor | Base64 heatmap |

---

*Documentation générée le 07/02/2026*
