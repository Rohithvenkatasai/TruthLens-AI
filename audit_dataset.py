
import csv
from pathlib import Path
from collections import Counter

from predict import predict_image

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(exist_ok=True)

results = []
errors = []

for category in ["real", "fake"]:

    folder = DATA_DIR / category

    for image_path in sorted(folder.iterdir()):

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".webp"
        ]:
            continue

        try:
            result = predict_image(str(image_path))

            actual = category
            predicted = result["prediction"]

            is_correct = actual == predicted

            results.append({
                "filename": image_path.name,
                "actual": actual,
                "predicted": predicted,
                "confidence": round(result["confidence"], 2),
                "real_probability": round(
                    result["probabilities"]["real"], 2
                ),
                "fake_probability": round(
                    result["probabilities"]["fake"], 2
                ),
                "correct": is_correct
            })

        except Exception as error:
            errors.append((image_path.name, str(error)))

        print(
            f"{image_path.name}: "
            f"{predicted.upper() if 'predicted' in locals() else 'ERROR'}"
            if not errors or errors[-1][0] != image_path.name
            else f"{image_path.name}: ERROR"
        )

# Calculate results
total = len(results)
correct = sum(item["correct"] for item in results)

accuracy = (correct / total * 100) if total else 0

print("\n========== DATASET AUDIT ==========")
print("Total evaluated:", total)
print("Correct:", correct)
print("Incorrect:", total - correct)
print(f"Accuracy: {accuracy:.2f}%")
print("Errors:", len(errors))

for category in ["real", "fake"]:

    subset = [
        item for item in results
        if item["actual"] == category
    ]

    correct_count = sum(
        item["correct"] for item in subset
    )

    count = len(subset)

    print(f"\n{category.upper()} IMAGES")
    print("Total:", count)
    print("Correct:", correct_count)
    print("Incorrect:", count - correct_count)

    if count:
        print(
            "Accuracy:",
            f"{correct_count / count * 100:.2f}%"
        )

# Prediction distribution
print("\nPrediction distribution:")

print(Counter(
    item["predicted"] for item in results
))

# Save CSV
csv_path = REPORT_DIR / "dataset_audit.csv"

if results:
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

# Save misclassified images
misclassified = [
    item for item in results
    if not item["correct"]
]

report_path = REPORT_DIR / "misclassified_images.txt"

with report_path.open("w") as file:

    file.write("TRUTHLENS AI - MISCLASSIFIED IMAGES\n\n")

    for item in misclassified:
        file.write(
            f'{item["filename"]} | '
            f'Actual: {item["actual"]} | '
            f'Predicted: {item["predicted"]} | '
            f'Confidence: {item["confidence"]}%\n'
        )

    for filename, error in errors:
        file.write(f"\nERROR: {filename}: {error}\n")

print("\nReports saved:")
print(csv_path)
print(report_path)
