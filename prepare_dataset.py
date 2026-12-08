from datasets import load_dataset
from pathlib import Path

from PIL import Image

DATASET_NAME = "TheKernel01/Tiny-GenImage"
SAMPLES_PER_CLASS = 100

DATA_DIR = Path("data")
REAL_DIR = DATA_DIR / "real"
FAKE_DIR = DATA_DIR / "fake"

REAL_DIR.mkdir(parents=True, exist_ok=True)
FAKE_DIR.mkdir(parents=True, exist_ok=True)

counts = {"real": 0, "fake": 0}

print("Loading Tiny-GenImage in streaming mode...")

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True,
)

for index, sample in enumerate(dataset):
    label = sample["label"]

    if label == 0:
        category = "real"
    elif label == 1:
        category = "fake"
    else:
        continue

    if counts[category] >= SAMPLES_PER_CLASS:
        continue

    image = sample["image"]

    if image is None:
        continue

    image = image.convert("RGB")

    output_dir = REAL_DIR if category == "real" else FAKE_DIR
    output_path = output_dir / f"{category}_{counts[category]:04d}.jpg"

    image.save(output_path, format="JPEG", quality=90)

    counts[category] += 1

    print(
        f"Saved {category}: "
        f"{counts[category]}/{SAMPLES_PER_CLASS}"
    )

    if (
        counts["real"] >= SAMPLES_PER_CLASS
        and counts["fake"] >= SAMPLES_PER_CLASS
    ):
        break

print("\nDataset preparation completed!")
print(f"Real images: {counts['real']}")
print(f"Fake images: {counts['fake']}")
