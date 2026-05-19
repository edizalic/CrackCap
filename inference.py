import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ============================================================
# CONFIGURATION & CONSTANTS
# ============================================================
IMAGE_WIDTH = 215
IMAGE_HEIGHT = 80
CODE_LENGTH = 4

# Must match the training script exactly
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
NUM_CLASSES = len(CHARSET)

idx_to_char = {i: ch for i, ch in enumerate(CHARSET)}


# ============================================================
# MODEL DEFINITION (Must match training architecture)
# ============================================================
class CaptchaCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((2, 6)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 6, 1024),
            nn.ReLU(inplace=True),
            # Dropout is technically ignored during model.eval() but kept for architecture match
            nn.Dropout(0.35),
        )

        self.head1 = nn.Linear(1024, num_classes)
        self.head2 = nn.Linear(1024, num_classes)
        self.head3 = nn.Linear(1024, num_classes)
        self.head4 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return [self.head1(x), self.head2(x), self.head3(x), self.head4(x)]


# ============================================================
# INFERENCE LOGIC
# ============================================================
def load_model(model_path: str, device: torch.device) -> nn.Module:
    model = CaptchaCNN(num_classes=NUM_CLASSES)

    # Load the checkpoint (map location handles loading GPU models on CPU if necessary)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()  # Set to evaluation mode (disables dropout, fixes batchnorm)

    return model


def predict_captcha(image_path: str, model: nn.Module, device: torch.device) -> str:
    # Use exact same preprocessing as val/test phase
    transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # Load and convert to grayscale
    image = Image.open(image_path).convert("L")

    # Apply transforms and add batch dimension: [1, 1, 80, 215]
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)  # Returns list of 4 tensors

        # Get the highest probability class for each character head
        predictions = [torch.argmax(out, dim=1).item() for out in outputs]

    # Map index integers back to their string characters
    decoded_string = "".join(idx_to_char[idx] for idx in predictions)
    return decoded_string


# ============================================================
# CLI ENTRY POINT
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a CAPTCHA image.")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the captcha image file."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/best_captcha_cnn.pt",
        help="Path to the trained PyTorch model (.pt file)."
    )

    args = parser.parse_args()

    # Detect hardware
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Validate files exist
    if not Path(args.model).exists():
        print(f"Error: Model not found at {args.model}")
        exit(1)

    if not Path(args.image).exists():
        print(f"Error: Image not found at {args.image}")
        exit(1)

    print(f"Loading model from: {args.model} on {device}")
    model = load_model(args.model, device)

    print(f"Predicting image: {args.image}")
    prediction = predict_captcha(args.image, model, device)

    print(f"\n---> Predicted CAPTCHA: {prediction} <---")