"""
GradCAM Visualization for Deepfake Detection.
Generates visual explanations showing which regions contributed to the prediction.
"""
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from typing import Optional, Union, List, Tuple
from pathlib import Path
import base64
from io import BytesIO

try:
    from pytorch_grad_cam import GradCAM, HiResCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False
    print("Warning: pytorch-grad-cam not installed. GradCAM visualization disabled.")


class DeepfakeExplainer:
    """
    Visual explanation generator for deepfake detection.

    Uses GradCAM to highlight regions that influenced the model's decision,
    helping users understand why an image was classified as real or fake.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: Optional[List[nn.Module]] = None,
        device: Optional[str] = None,
        cam_method: str = 'gradcam'
    ):
        """
        Initialize the explainer.

        Args:
            model: The CNN model to explain
            target_layers: Layers to compute CAM from (default: last conv layer)
            device: Device to use
            cam_method: CAM method ('gradcam', 'hirescam', 'gradcam++')
        """
        if not GRADCAM_AVAILABLE:
            raise ImportError("pytorch-grad-cam is required for visualization")

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.model.eval()

        # Find target layers if not specified
        if target_layers is None:
            target_layers = self._find_target_layers()

        self.target_layers = target_layers

        # Initialize CAM
        use_cuda = self.device == 'cuda'
        if cam_method == 'gradcam':
            self.cam = GradCAM(model=model, target_layers=target_layers)
        elif cam_method == 'hirescam':
            self.cam = HiResCAM(model=model, target_layers=target_layers)
        elif cam_method == 'gradcam++':
            self.cam = GradCAMPlusPlus(model=model, target_layers=target_layers)
        else:
            self.cam = GradCAM(model=model, target_layers=target_layers)

    def _find_target_layers(self) -> List[nn.Module]:
        """Find the best target layer(s) for GradCAM visualization."""
        target_layers = []

        # Check if model has backbone (EfficientNet structure)
        if hasattr(self.model, 'backbone'):
            backbone = self.model.backbone

            # For EfficientNet, use an earlier block for better spatial resolution
            # Last blocks have very small feature maps, earlier ones are better for heatmaps
            if hasattr(backbone, 'blocks') and len(backbone.blocks) > 3:
                # Use block -3 (around 14x14 feature maps) for better visualization
                target_layers = [backbone.blocks[-3]]
            elif hasattr(backbone, 'blocks') and len(backbone.blocks) > 0:
                target_layers = [backbone.blocks[-1]]
            elif hasattr(backbone, 'conv_head'):
                # Fallback to conv_head if no blocks
                target_layers = [backbone.conv_head]
            else:
                # Fallback: find last Conv2d with spatial dims > 1x1
                for module in reversed(list(backbone.modules())):
                    if isinstance(module, nn.Conv2d) and module.kernel_size != (1, 1):
                        target_layers = [module]
                        break

        if not target_layers:
            # Fallback: search entire model
            for module in reversed(list(self.model.modules())):
                if isinstance(module, nn.Conv2d):
                    target_layers = [module]
                    break

        if not target_layers:
            raise ValueError("Could not find convolutional layers in model")

        return target_layers

    def generate_heatmap(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image],
        target_class: Optional[int] = None,
        eigen_smooth: bool = True
    ) -> np.ndarray:
        """
        Generate GradCAM heatmap for an image.

        Args:
            image: Input image (tensor [3, H, W] or [B, 3, H, W])
            target_class: Class to generate CAM for (default: predicted class)
            eigen_smooth: Whether to use eigen smoothing

        Returns:
            heatmap: Grayscale heatmap [H, W] with values in [0, 1]
        """
        # Prepare input tensor
        input_tensor = self._prepare_input(image)

        # Determine target class if not specified
        if target_class is None:
            with torch.no_grad():
                output = self.model(input_tensor)
                target_class = output.argmax(dim=1).item()

        # Create target
        targets = [ClassifierOutputTarget(target_class)]

        # Generate CAM
        grayscale_cam = self.cam(
            input_tensor=input_tensor,
            targets=targets,
            eigen_smooth=eigen_smooth
        )

        return grayscale_cam[0]  # Return first (and only) batch item

    def overlay_heatmap(
        self,
        image: Union[np.ndarray, Image.Image],
        heatmap: np.ndarray,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Overlay heatmap on original image.

        Args:
            image: Original image (H, W, 3) RGB, values in [0, 255] or [0, 1]
            heatmap: Grayscale heatmap (H, W) in [0, 1]
            colormap: OpenCV colormap to use
            alpha: Transparency of overlay

        Returns:
            visualization: Overlaid image (H, W, 3) RGB
        """
        # Convert PIL to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)

        # Ensure image is float in [0, 1]
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0

        # Resize heatmap to match image size
        if heatmap.shape[:2] != image.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

        # Create visualization
        visualization = show_cam_on_image(
            image,
            heatmap,
            use_rgb=True,
            image_weight=1 - alpha
        )

        return visualization

    def explain(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image, str],
        original_image: Optional[Union[np.ndarray, Image.Image]] = None,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        Generate complete explanation for an image.

        Args:
            image: Input image for model (preprocessed tensor or path)
            original_image: Original image for overlay (optional)
            target_class: Target class for CAM

        Returns:
            heatmap: Grayscale heatmap
            visualization: Overlay visualization
            info: Dictionary with prediction info
        """
        # Load image if path
        if isinstance(image, str):
            original_image = Image.open(image).convert('RGB')
            image = self._preprocess_image(original_image)

        # Generate heatmap
        heatmap = self.generate_heatmap(image, target_class)

        # Get prediction info
        input_tensor = self._prepare_input(image)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_class = logits.argmax(dim=1).item()
            confidence = probs[0, pred_class].item()

        info = {
            'predicted_class': pred_class,
            'confidence': confidence,
            'is_deepfake': pred_class == 1,
            'deepfake_probability': probs[0, 1].item(),
            'real_probability': probs[0, 0].item()
        }

        # Create visualization if original image provided
        if original_image is not None:
            visualization = self.overlay_heatmap(original_image, heatmap)
        else:
            # Create pseudo-visualization from input tensor
            if isinstance(image, torch.Tensor):
                img_np = self._tensor_to_image(image)
            else:
                img_np = np.array(image)
            visualization = self.overlay_heatmap(img_np, heatmap)

        return heatmap, visualization, info

    def explain_to_base64(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image, str],
        original_image: Optional[Union[np.ndarray, Image.Image]] = None,
        target_class: Optional[int] = None
    ) -> Tuple[str, dict]:
        """
        Generate explanation and return as base64 encoded image.

        Args:
            image: Input image
            original_image: Original image for overlay
            target_class: Target class

        Returns:
            base64_image: Base64 encoded visualization
            info: Prediction info
        """
        heatmap, visualization, info = self.explain(
            image, original_image, target_class
        )

        # Convert to base64
        img_pil = Image.fromarray(visualization)
        buffer = BytesIO()
        img_pil.save(buffer, format='PNG')
        base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return f"data:image/png;base64,{base64_str}", info

    def _prepare_input(self, image: Union[torch.Tensor, np.ndarray, Image.Image]) -> torch.Tensor:
        """Prepare image for model input."""
        if isinstance(image, torch.Tensor):
            if image.dim() == 3:
                image = image.unsqueeze(0)
            return image.to(self.device)

        # Convert to tensor
        if isinstance(image, Image.Image):
            image = np.array(image)

        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0

        # HWC to CHW
        if image.ndim == 3 and image.shape[-1] == 3:
            image = np.transpose(image, (2, 0, 1))

        tensor = torch.from_numpy(image).float()
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)

        return tensor.to(self.device)

    def _preprocess_image(
        self,
        image: Image.Image,
        size: int = 380
    ) -> torch.Tensor:
        """Preprocess PIL image for model."""
        # Resize
        image = image.resize((size, size), Image.BILINEAR)

        # To numpy and normalize
        img_np = np.array(image).astype(np.float32) / 255.0

        # Normalize with ImageNet stats
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = (img_np - mean) / std

        # To tensor
        tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float()

        return tensor

    def _tensor_to_image(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor back to displayable image."""
        if tensor.dim() == 4:
            tensor = tensor[0]

        img = tensor.cpu().numpy()
        img = np.transpose(img, (1, 2, 0))

        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = img * std + mean

        img = np.clip(img, 0, 1)

        return img


def create_explainer(
    model: nn.Module,
    device: Optional[str] = None,
    method: str = 'gradcam'
) -> Optional[DeepfakeExplainer]:
    """
    Factory function to create an explainer.

    Args:
        model: Model to explain
        device: Device to use
        method: CAM method

    Returns:
        DeepfakeExplainer or None if unavailable
    """
    if not GRADCAM_AVAILABLE:
        print("GradCAM not available. Install pytorch-grad-cam.")
        return None

    return DeepfakeExplainer(model=model, device=device, cam_method=method)


def generate_heatmap_simple(
    model: nn.Module,
    image_path: str,
    device: Optional[str] = None
) -> Optional[str]:
    """
    Simple function to generate heatmap as base64.

    Args:
        model: Trained model
        image_path: Path to image
        device: Device to use

    Returns:
        Base64 encoded heatmap image or None
    """
    if not GRADCAM_AVAILABLE:
        return None

    explainer = create_explainer(model, device)
    if explainer is None:
        return None

    base64_img, _ = explainer.explain_to_base64(image_path)
    return base64_img
