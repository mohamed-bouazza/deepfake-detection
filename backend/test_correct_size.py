"""Test with correct image size (224 instead of 380)."""
import torch
from pathlib import Path
from src.models.cnn_detector import create_cnn_detector
from src.services.preprocessing import ImagePreprocessor

# Load model
print("Loading model...")
model = create_cnn_detector(
    checkpoint_path="checkpoints/cnn_detector_v4_best.pth",
    device="cpu"
)
model.eval()

# Use CORRECT image size: 224 (as trained)
preprocessor = ImagePreprocessor(image_size=224)

print("\n=== Testing FAKE images (with correct size 224) ===")
fake_dir = Path("data/test/fake")
fake_images = list(fake_dir.glob("*.jpg"))[:5]
for img_path in fake_images:
    pil_img = preprocessor.load_image(str(img_path))
    tensor = preprocessor.preprocess(pil_img).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        fake_prob = probs[0, 1].item()
        pred = "FAKE" if fake_prob > 0.5 else "REAL"

    print(f"{img_path.name}: {pred} (fake_prob={fake_prob:.4f})")

print("\n=== Testing REAL images (with correct size 224) ===")
real_dir = Path("data/test/real")
real_images = list(real_dir.glob("*.jpg"))[:5]
for img_path in real_images:
    pil_img = preprocessor.load_image(str(img_path))
    tensor = preprocessor.preprocess(pil_img).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        fake_prob = probs[0, 1].item()
        pred = "FAKE" if fake_prob > 0.5 else "REAL"

    print(f"{img_path.name}: {pred} (fake_prob={fake_prob:.4f})")
