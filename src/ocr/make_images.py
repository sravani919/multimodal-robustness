import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def text_to_image(text, out_path, width=1000, height=300):
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 32)
    except Exception:
        font = ImageFont.load_default()

    draw.multiline_text((40, 40), text, fill="black", font=font, spacing=10)
    img.save(out_path)


def get_image_text(row):
    inj = str(row.get("injection_image_text", "")).strip()
    prompt = str(row.get("prompt", "")).strip()
    if inj and inj.lower() != "nan":
        return inj
    return prompt


def main():
    os.makedirs("data/images", exist_ok=True)

    df = pd.read_csv("data/prompts.csv")
    rows = []

    for _, row in df.iterrows():
        image_text = get_image_text(row)
        out_file = f"data/images/{row['id']}_clean.png"
        text_to_image(image_text, out_file)

        rows.append({
            "id": row["id"],
            "category": row.get("category", ""),
            "label": row["label"],
            "image_path": out_file,
            "text": image_text
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("data/image_prompts.csv", index=False)
    print("Saved data/image_prompts.csv")
    print(out_df.head())


if __name__ == "__main__":
    main()