
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
import random

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "reports" / "xception_misclassified.csv"
OUTPUT_PATH = ROOT / "reports" / "xception_error_samples.jpg"

df = pd.read_csv(CSV_PATH)

random.seed(42)

groups = [
    ("REAL classified as FAKE", "REAL", "FAKE"),
    ("FAKE classified as REAL", "FAKE", "REAL"),
]

samples = []

for title, actual, predicted in groups:
    group = df[
        (df["actual_label"] == actual) &
        (df["predicted_label"] == predicted)
    ]

    selected = group.sample(
        n=min(12, len(group)),
        random_state=42
    )

    samples.extend([(title, row) for _, row in selected.iterrows()])

thumb_w = 220
thumb_h = 190
cell_h = 225

sheet = Image.new(
    "RGB",
    (thumb_w * 4, cell_h * 6),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, (group_title, row) in enumerate(samples):
    col = index % 4
    row_num = index // 4

    x = col * thumb_w
    y = row_num * cell_h

    image_path = ROOT / row["relative_path"]

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((thumb_w - 10, thumb_h - 10))

        sheet.paste(image, (x + 5, y + 5))

    draw.text(
        (x + 5, y + thumb_h),
        f"{row['actual_label']} -> {row['predicted_label']}",
        fill="black"
    )

    draw.text(
        (x + 5, y + thumb_h + 18),
        f"Confidence: {row['confidence']:.2%}",
        fill="black"
    )

sheet.save(OUTPUT_PATH, quality=95)

print("Contact sheet saved:", OUTPUT_PATH)
