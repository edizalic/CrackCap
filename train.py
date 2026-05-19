import csv
import time
import random
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_DIRS = [
    PROJECT_DIR / "data_sets/train_arial",
    PROJECT_DIR / "data_sets/train_verdana",
    PROJECT_DIR / "data_sets/train_tahoma",
]

VAL_DIRS = [
    PROJECT_DIR / "data_sets/val_arial",
    PROJECT_DIR / "data_sets/val_verdana",
    PROJECT_DIR / "data_sets/val_tahoma",
]

TEST_DIRS = [
    PROJECT_DIR / "data_sets/test_arial",
    PROJECT_DIR / "data_sets/test_verdana",
    PROJECT_DIR / "data_sets/test_tahoma",
]

IMAGE_WIDTH = 215
IMAGE_HEIGHT = 80
CODE_LENGTH = 4

CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
NUM_CLASSES = len(CHARSET)

BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Crucial for large datasets on Windows.
# 4 workers will stream images from disk in parallel during training.
NUM_WORKERS = 4

USE_AMP = True

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_captcha_cnn.pt"
LAST_MODEL_PATH = MODEL_DIR / "last_captcha_cnn.pt"

SEED = 42


# ============================================================
# REPRODUCIBILITY / PERFORMANCE
# ============================================================

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)
torch.backends.cudnn.benchmark = True

# ============================================================
# CHAR MAPPING
# ============================================================

char_to_idx = {ch: i for i, ch in enumerate(CHARSET)}
idx_to_char = {i: ch for ch, i in char_to_idx.items()}


def encode_label(label: str) -> torch.Tensor:
    if len(label) != CODE_LENGTH:
        raise ValueError(f"Invalid label length: {label}")
    return torch.tensor([char_to_idx[ch] for ch in label], dtype=torch.long)


def decode_prediction(pred_indices: torch.Tensor) -> str:
    return "".join(idx_to_char[int(i)] for i in pred_indices)


# ============================================================
# DATASET (STREAMING OPTIMIZED FOR LARGE DATASETS)
# ============================================================

class CaptchaDataset(Dataset):
    def __init__(self, root_dir: Path, transform=None):
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / "images"
        self.labels_csv = self.root_dir / "labels.csv"
        self.transform = transform

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images folder not found: {self.images_dir}")
        if not self.labels_csv.exists():
            raise FileNotFoundError(f"labels.csv not found: {self.labels_csv}")

        # Store only paths and labels (instant startup, ultra-low memory)
        self.samples: List[Tuple[Path, str]] = []

        with open(self.labels_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append((self.images_dir / row["filename"], row["label"]))

        print(f"Registered {len(self.samples)} sample paths from {root_dir.name}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Background workers will execute this on-the-fly during training
        image_path, label = self.samples[idx]

        # Read from disk only when requested by the current batch
        image = Image.open(image_path).convert("L")

        if self.transform:
            image = self.transform(image)

        target = encode_label(label)
        return image, target


def build_dataset(dirs: List[Path], transform) -> ConcatDataset:
    return ConcatDataset([CaptchaDataset(d, transform=transform) for d in dirs])


# ============================================================
# MODEL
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

            # OPTIMIZATION: Shrink the grid from (4, 12) to (2, 6)
            # This allows the network to find floating characters much faster.
            nn.AdaptiveAvgPool2d((2, 6)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            # Input is now 3072 instead of 12288.
            # We give it 1024 neurons to figure out the shifting logic.
            nn.Linear(256 * 2 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
        )

        # The 4 independent heads can now find characters anywhere in the image
        self.head1 = nn.Linear(1024, num_classes)
        self.head2 = nn.Linear(1024, num_classes)
        self.head3 = nn.Linear(1024, num_classes)
        self.head4 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)

        return [
            self.head1(x),
            self.head2(x),
            self.head3(x),
            self.head4(x),
        ]


# ============================================================
# METRICS
# ============================================================

def compute_loss(outputs, targets, criterion):
    loss = 0.0
    for i in range(CODE_LENGTH):
        loss = loss + criterion(outputs[i], targets[:, i])
    return loss / CODE_LENGTH


def compute_accuracies(outputs, targets):
    preds = torch.stack([torch.argmax(out, dim=1) for out in outputs], dim=1)
    char_correct = (preds == targets).sum().item()
    total_chars = targets.numel()
    full_correct = (preds == targets).all(dim=1).sum().item()

    return char_correct / total_chars, full_correct / targets.size(0)


# ============================================================
# TRAIN / EVAL
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss, total_char_acc, total_full_acc, total_batches = 0.0, 0.0, 0.0, 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda" and USE_AMP:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = compute_loss(outputs, targets, criterion)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = compute_loss(outputs, targets, criterion)
            loss.backward()
            optimizer.step()

        char_acc, full_acc = compute_accuracies(outputs, targets)
        total_loss += loss.item()
        total_char_acc += char_acc
        total_full_acc += full_acc
        total_batches += 1

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "char_acc": f"{char_acc:.4f}"})

    return {"loss": total_loss / total_batches, "char_acc": total_char_acc / total_batches,
            "full_acc": total_full_acc / total_batches}


@torch.no_grad()
def evaluate(model, loader, criterion, device, name="Validation"):
    model.eval()
    total_loss, total_char_correct, total_chars, total_full_correct, total_codes = 0.0, 0, 0, 0, 0

    # Fixed syntax: No walrus operator inside the loop declaration
    for images, targets in tqdm(loader, desc=name, leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if device.type == "cuda" and USE_AMP:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = compute_loss(outputs, targets, criterion)
        else:
            outputs = model(images)
            loss = compute_loss(outputs, targets, criterion)

        preds = torch.stack([torch.argmax(out, dim=1) for out in outputs], dim=1)
        total_loss += loss.item() * images.size(0)
        total_char_correct += (preds == targets).sum().item()
        total_chars += targets.numel()
        total_full_correct += (preds == targets).all(dim=1).sum().item()
        total_codes += targets.size(0)

    return {"loss": total_loss / total_codes, "char_acc": total_char_correct / total_chars,
            "full_acc": total_full_correct / total_codes}


def save_checkpoint(path, model, optimizer, epoch, best_full_acc):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_full_acc": best_full_acc,
        "charset": CHARSET,
    }, path)


# ============================================================
# MAIN
# ============================================================

def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device: CUDA GPU ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("Device: CPU - WARNING: Training will be slow.")

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    print("\n--- Initializing Datasets (Fast Indexing) ---")
    train_dataset = build_dataset(TRAIN_DIRS, transform=train_transform)
    val_dataset = build_dataset(VAL_DIRS, transform=eval_transform)
    test_dataset = build_dataset(TEST_DIRS, transform=eval_transform)

    print(f"\nTotal Train Samples: {len(train_dataset)}")
    print(f"Total Val Samples: {len(val_dataset)}")
    print(f"Total Test Samples: {len(test_dataset)}\n")

    pin_memory = (device.type == "cuda")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=pin_memory, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=pin_memory, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                             pin_memory=pin_memory, persistent_workers=True)

    model = CaptchaCNN(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and USE_AMP))

    best_full_acc = 0.0
    print("Starting training loop...\n")

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        print(f"Epoch {epoch}/{EPOCHS}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_metrics = evaluate(model, val_loader, criterion, device, "Validation")

        scheduler.step(val_metrics["full_acc"])
        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_metrics['loss']:.4f} | Train Char Acc: {train_metrics['char_acc']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Char Acc: {val_metrics['char_acc']:.4f} | Val Full Acc: {val_metrics['full_acc']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        save_checkpoint(LAST_MODEL_PATH, model, optimizer, epoch, best_full_acc)

        if val_metrics["full_acc"] > best_full_acc:
            best_full_acc = val_metrics["full_acc"]
            save_checkpoint(BEST_MODEL_PATH, model, optimizer, epoch, best_full_acc)
            print(f"-> Saved new best model. Val Full Acc: {best_full_acc:.4f}")
        print()

    print("Training complete. Evaluating on test set...")
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device, "Test")
    print(
        f"\nFinal Test Results -> Loss: {test_metrics['loss']:.4f} | Char Acc: {test_metrics['char_acc']:.4f} | Full-Code Acc: {test_metrics['full_acc']:.4f}")


if __name__ == "__main__":
    main()