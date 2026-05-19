import csv
import random
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

DATASET_DIR = Path("data_sets/train_arial")

images_dir = DATASET_DIR / "images"
labels_csv = DATASET_DIR / "labels.csv"

samples = []

with open(labels_csv, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        samples.append((row["filename"], row["label"]))

random.shuffle(samples)

for filename, label in samples[:10]:
    img_path = images_dir / filename
    img = Image.open(img_path).convert("L")

    print(filename, "=>", label)

    plt.imshow(img, cmap="gray")
    plt.title(f"Label: {label}")
    plt.axis("off")
    plt.show()