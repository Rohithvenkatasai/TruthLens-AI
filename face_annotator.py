
from PIL import ImageDraw, ImageFont


def annotate_predictions(annotated_image, face_details, predictions):
    """
    Draw REAL/FAKE predictions on detected face boxes.
    """

    image = annotated_image.copy()
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("Arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()

    for detail, result in zip(face_details, predictions):

        x1, y1, x2, y2 = detail["box"]

        label = result["prediction"]
        confidence = result["confidence"]

        if label == "FAKE":
            color = (255, 0, 0)
        else:
            color = (0, 180, 0)

        text = (
            f'Face {detail["face_number"]}: '
            f'{label} ({confidence:.1f}%)'
        )

        # Draw prediction rectangle
        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=5
        )

        # Calculate text background size
        text_box = draw.textbbox(
            (x1, y1),
            text,
            font=font
        )

        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]

        text_y = max(0, y1 - text_height - 12)

        # Draw text background
        draw.rectangle(
            (
                x1,
                text_y,
                x1 + text_width + 12,
                text_y + text_height + 10
            ),
            fill=color
        )

        # Draw prediction text
        draw.text(
            (x1 + 6, text_y + 4),
            text,
            fill=(255, 255, 255),
            font=font
        )

    return image
