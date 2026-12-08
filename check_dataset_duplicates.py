
from pathlib import Path
from collections import defaultdict
from PIL import Image
import hashlib

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "test"

extensions = {".png", ".jpg", ".jpeg", ".webp"}

hash_groups = defaultdict(list)

for class_name in ["real", "fake"]:
    folder = DATASET / class_name

    for path in folder.iterdir():
        if path.suffix.lower() not in extensions:
            continue

        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                digest = hashlib.sha256(
                    image.tobytes()
                ).hexdigest()

            hash_groups[digest].append(
                (class_name.upper(), path.name)
            )

        except Exception as error:
            print("Could not process:", path.name, error)

duplicates = {
    digest: files
    for digest, files in hash_groups.items()
    if len(files) > 1
}

cross_class = {
    digest: files
    for digest, files in duplicates.items()
    if len({item[0] for item in files}) > 1
}

print("\n========== DATASET DUPLICATE AUDIT ==========")
print("Unique image hashes:", len(hash_groups))
print("Duplicate groups:", len(duplicates))
print("Cross-class duplicate groups:", len(cross_class))

print("\nFirst 20 duplicate groups:")

for files in list(duplicates.values())[:20]:
    print(files)

print("\nCross-class duplicates:")

for files in cross_class.values():
    print(files)
