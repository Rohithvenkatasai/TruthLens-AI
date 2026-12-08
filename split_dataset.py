import random
import shutil
from pathlib import Path

random.seed(42)

SOURCE_DIR = Path("data")
OUTPUT_DIR = Path("data/split")

for category in ["real", "fake"]:
    images = list((SOURCE_DIR / category).glob("*.jpg"))
    random.shuffle(images)

    split_index = int(len(images) * 0.8)

    train_images = images[:split_index]
    val_images = images[split_index:]

    for split_name, split_images in [
        ("train", train_images),
        ("val", val_images),
    ]:
        destination = OUTPUT_DIR / split_name / category
        destination.mkdir(parents=True, exist_ok=True)

        for image in split_images:
            shutil.copy2(image, destination / image.name)

    print(
        f"{category}: "
        f"{len(train_images)} train, "
        f"{len(val_images)} validation"
    )

print("Dataset split completed!")
