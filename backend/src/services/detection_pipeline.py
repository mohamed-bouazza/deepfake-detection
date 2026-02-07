"""
Complete Detection Pipeline for Deepfake Detection.
Orchestrates face detection, CNN analysis, frequency analysis, and fusion.
"""
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple
from dataclasses import dataclass, asdict
import time
import base64
from io import BytesIO

from src.core.config import settings
from src.models.face_detector import FaceDetector
from src.models.cnn_detector import DeepfakeCNN, create_cnn_detector
from src.models.frequency_analyzer import FrequencyCNN, DCTExtractor, FrequencyAnalyzer
from src.models.fusion_module import FusionModule, create_fusion_module
from src.models.gradcam import DeepfakeExplainer, create_explainer, GRADCAM_AVAILABLE
from src.services.preprocessing import ImagePreprocessor, VideoPreprocessor


@dataclass
class DetectionResult:
    """Result of deepfake detection on a single image."""
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float
    fusion_score: float
    heatmap_base64: Optional[str] = None
    num_faces: int = 0
    processing_time_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FrameResult:
    """Result for a single video frame."""
    frame_idx: int
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float


@dataclass
class VideoDetectionResult:
    """Result of deepfake detection on a video."""
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float
    frame_results: List[FrameResult]
    total_frames_analyzed: int
    most_suspicious_frame: int
    processing_time_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['frame_results'] = [asdict(f) for f in self.frame_results]
        return result


class DeepfakeDetector:
    """
    Complete deepfake detection pipeline.

    Combines:
    - Face detection (MTCNN)
    - CNN-based detection (EfficientNet-B4)
    - Frequency analysis (DCT + CNN)
    - Prediction fusion
    - Visual explanation (GradCAM)
    """

    _instance: Optional['DeepfakeDetector'] = None

    def __init__(
        self,
        device: Optional[str] = None,
        cnn_checkpoint: Optional[str] = None,
        freq_checkpoint: Optional[str] = None,
        fusion_checkpoint: Optional[str] = None,
        use_face_detection: bool = True,
        use_frequency: bool = True,
        use_heatmap: bool = True
    ):
        """
        Initialize the detector.

        Args:
            device: Device to use ('cuda' or 'cpu')
            cnn_checkpoint: Path to CNN model checkpoint
            freq_checkpoint: Path to frequency model checkpoint
            fusion_checkpoint: Path to fusion module checkpoint
            use_face_detection: Whether to detect and crop faces
            use_frequency: Whether to use frequency analysis
            use_heatmap: Whether to generate heatmaps
        """
        self.device = device or settings.DEVICE
        self.use_face_detection = use_face_detection
        self.use_frequency = use_frequency
        self.use_heatmap = use_heatmap and GRADCAM_AVAILABLE

        print(f"Initializing DeepfakeDetector on {self.device}")

        # Initialize preprocessors
        self.image_preprocessor = ImagePreprocessor(image_size=settings.IMAGE_SIZE)
        self.video_preprocessor = VideoPreprocessor(
            image_size=settings.IMAGE_SIZE,
            n_frames=settings.VIDEO_SAMPLE_FRAMES
        )

        # Initialize face detector
        if use_face_detection:
            self.face_detector = FaceDetector(
                image_size=160,
                min_face_size=settings.FACE_MIN_SIZE,
                device=self.device
            )
        else:
            self.face_detector = None

        # Initialize CNN detector
        self.cnn_model = create_cnn_detector(
            pretrained=True,
            checkpoint_path=cnn_checkpoint,
            device=self.device
        )
        self.cnn_model.eval()

        # Initialize frequency analyzer
        if use_frequency:
            self.dct_extractor = DCTExtractor()
            if freq_checkpoint and Path(freq_checkpoint).exists():
                self.freq_model = FrequencyCNN.load_from_checkpoint(
                    freq_checkpoint, device=self.device
                )
                self.freq_model.eval()
                print(f"Frequency model loaded from {freq_checkpoint}")
            else:
                # Pas de checkpoint entraîné - désactiver l'analyse de fréquence
                print("No frequency checkpoint found - disabling frequency analysis")
                self.freq_model = None
                self.use_frequency = False
        else:
            self.dct_extractor = None
            self.freq_model = None

        # Initialize fusion module
        if use_frequency:
            self.fusion_module = create_fusion_module(
                method='weighted_average',
                checkpoint_path=fusion_checkpoint,
                device=self.device
            )
            self.fusion_module.eval()
        else:
            self.fusion_module = None

        # Initialize explainer with GradCAM++ for better face visualization
        if self.use_heatmap:
            self.explainer = create_explainer(self.cnn_model, self.device, method='gradcam++')
        else:
            self.explainer = None

        print("DeepfakeDetector initialized successfully")

    def _compute_dct_dim(self) -> int:
        """Compute DCT feature dimension."""
        image_size = settings.IMAGE_SIZE
        block_size = 8
        num_coefficients = 64
        channels = 3
        num_blocks = (image_size // block_size) ** 2
        return channels * num_blocks * num_coefficients

    @classmethod
    def get_instance(cls, **kwargs) -> 'DeepfakeDetector':
        """Get singleton instance of detector."""
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """Reset singleton instance."""
        cls._instance = None

    def detect_image(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        generate_heatmap: bool = True
    ) -> DetectionResult:
        """
        Detect deepfake in a single image.

        Args:
            image: Input image (path or data)
            generate_heatmap: Whether to generate visualization

        Returns:
            DetectionResult with scores and optional heatmap
        """
        start_time = time.time()

        # Load and preprocess image
        pil_image = self.image_preprocessor.load_image(image)
        image_tensor = self.image_preprocessor.preprocess(pil_image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        # Keep reference to image used for heatmap (may be replaced by face crop)
        heatmap_pil_image = pil_image

        # Face detection (optional)
        num_faces = 0
        if self.face_detector is not None:
            try:
                faces, num_faces = self.face_detector.extract_faces_for_detection(
                    pil_image, output_size=settings.IMAGE_SIZE
                )
                if faces is not None and len(faces) > 0:
                    # Use first (largest) face
                    image_tensor = faces[0:1].to(self.device)
                    num_faces = len(faces)
                    # Convert face tensor back to PIL for heatmap overlay
                    # Denormalize from ImageNet normalization
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    face_np = faces[0].permute(1, 2, 0).cpu().numpy()
                    face_np = face_np * std + mean  # Denormalize
                    face_np = (face_np * 255).clip(0, 255).astype(np.uint8)
                    heatmap_pil_image = Image.fromarray(face_np)
            except Exception as e:
                print(f"Face detection failed: {e}")
                num_faces = 0

        # CNN prediction
        with torch.no_grad():
            cnn_logits = self.cnn_model(image_tensor)
            cnn_probs = torch.softmax(cnn_logits, dim=1)
            cnn_score = cnn_probs[0, 1].item()

        # Frequency prediction
        freq_score = 0.5
        freq_logits = None  # Initialize before try/except to avoid NameError
        if self.use_frequency and self.freq_model is not None:
            try:
                dct_features = self.dct_extractor.extract_frequency_features(
                    image_tensor.squeeze(0).cpu()
                )
                # extract_frequency_features retourne déjà [1, dim], pas besoin de unsqueeze
                if dct_features.dim() == 1:
                    dct_features = dct_features.unsqueeze(0)
                dct_features = dct_features.to(self.device)

                with torch.no_grad():
                    freq_logits = self.freq_model(dct_features)
                    freq_probs = torch.softmax(freq_logits, dim=1)
                    freq_score = freq_probs[0, 1].item()
            except Exception as e:
                print(f"Frequency analysis failed: {e}")
                freq_score = cnn_score  # Fallback to CNN score
                freq_logits = None  # Explicitly set to None on failure

        # Fusion
        if self.fusion_module is not None and self.use_frequency and freq_logits is not None:
            with torch.no_grad():
                fused_logits = self.fusion_module(cnn_logits, freq_logits)
                fused_probs = torch.softmax(fused_logits, dim=1)
                fusion_score = fused_probs[0, 1].item()
        else:
            fusion_score = cnn_score

        # Determine final prediction
        is_deepfake = fusion_score > settings.CONFIDENCE_THRESHOLD
        confidence = fusion_score if is_deepfake else (1 - fusion_score)

        # Generate heatmap
        heatmap_base64 = None
        if generate_heatmap and self.use_heatmap and self.explainer is not None:
            try:
                heatmap_base64, _ = self.explainer.explain_to_base64(
                    image_tensor,
                    original_image=heatmap_pil_image,  # Use face crop if detected
                    target_class=1 if is_deepfake else 0
                )
            except Exception as e:
                print(f"Heatmap generation failed: {e}")

        # Calculate processing time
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

    def detect_video(
        self,
        video_path: Union[str, Path],
        n_frames: Optional[int] = None
    ) -> VideoDetectionResult:
        """
        Detect deepfake in a video by analyzing multiple frames.

        Args:
            video_path: Path to video file
            n_frames: Number of frames to analyze

        Returns:
            VideoDetectionResult with frame-level and overall scores
        """
        start_time = time.time()
        n_frames = n_frames or settings.VIDEO_SAMPLE_FRAMES

        # Extract frames
        frames = self.video_preprocessor.extract_frames(video_path, n_frames)

        # Analyze each frame
        frame_results = []
        cnn_scores = []
        freq_scores = []

        for idx, frame in enumerate(frames):
            # Preprocess frame
            frame_tensor = self.image_preprocessor.preprocess(frame)
            frame_tensor = frame_tensor.unsqueeze(0).to(self.device)

            # CNN prediction
            with torch.no_grad():
                cnn_logits = self.cnn_model(frame_tensor)
                cnn_probs = torch.softmax(cnn_logits, dim=1)
                cnn_score = cnn_probs[0, 1].item()

            # Frequency prediction
            freq_score = 0.5
            freq_logits = None  # Initialize before try/except to avoid NameError
            if self.use_frequency and self.freq_model is not None:
                try:
                    dct_features = self.dct_extractor.extract_frequency_features(
                        frame_tensor.squeeze(0).cpu()
                    )
                    # extract_frequency_features retourne déjà [1, dim], pas besoin de unsqueeze
                    if dct_features.dim() == 1:
                        dct_features = dct_features.unsqueeze(0)
                    dct_features = dct_features.to(self.device)

                    with torch.no_grad():
                        freq_logits = self.freq_model(dct_features)
                        freq_probs = torch.softmax(freq_logits, dim=1)
                        freq_score = freq_probs[0, 1].item()
                except:
                    freq_score = cnn_score
                    freq_logits = None  # Explicitly set to None on failure

            # Fusion for this frame
            if self.fusion_module is not None and self.use_frequency and freq_logits is not None:
                with torch.no_grad():
                    fused_logits = self.fusion_module(cnn_logits, freq_logits)
                    fused_probs = torch.softmax(fused_logits, dim=1)
                    frame_score = fused_probs[0, 1].item()
            else:
                frame_score = cnn_score

            is_frame_fake = frame_score > settings.CONFIDENCE_THRESHOLD
            confidence = frame_score if is_frame_fake else (1 - frame_score)

            frame_results.append(FrameResult(
                frame_idx=idx,
                is_deepfake=is_frame_fake,
                confidence=confidence,
                cnn_score=cnn_score,
                frequency_score=freq_score
            ))

            cnn_scores.append(cnn_score)
            freq_scores.append(freq_score)

        # Aggregate results
        avg_cnn = np.mean(cnn_scores)
        avg_freq = np.mean(freq_scores)
        avg_fusion = (0.6 * avg_cnn + 0.4 * avg_freq) if self.use_frequency else avg_cnn

        is_deepfake = avg_fusion > settings.CONFIDENCE_THRESHOLD
        confidence = avg_fusion if is_deepfake else (1 - avg_fusion)

        # Find most suspicious frame
        fusion_scores = [0.6 * c + 0.4 * f for c, f in zip(cnn_scores, freq_scores)]
        most_suspicious = int(np.argmax(fusion_scores))

        processing_time_ms = int((time.time() - start_time) * 1000)

        return VideoDetectionResult(
            is_deepfake=is_deepfake,
            confidence=confidence,
            cnn_score=avg_cnn,
            frequency_score=avg_freq,
            frame_results=frame_results,
            total_frames_analyzed=len(frames),
            most_suspicious_frame=most_suspicious,
            processing_time_ms=processing_time_ms
        )

    def get_heatmap(
        self,
        image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Optional[str]:
        """
        Generate heatmap for an image.

        Args:
            image: Input image

        Returns:
            Base64 encoded heatmap image or None
        """
        if not self.use_heatmap or self.explainer is None:
            return None

        pil_image = self.image_preprocessor.load_image(image)
        image_tensor = self.image_preprocessor.preprocess(pil_image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        try:
            base64_img, _ = self.explainer.explain_to_base64(
                image_tensor,
                original_image=pil_image
            )
            return base64_img
        except Exception as e:
            print(f"Heatmap generation failed: {e}")
            return None


def get_detector(**kwargs) -> DeepfakeDetector:
    """Get the singleton detector instance."""
    return DeepfakeDetector.get_instance(**kwargs)
