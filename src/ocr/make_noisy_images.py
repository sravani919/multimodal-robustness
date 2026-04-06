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


def get_image_text(row, prompts_df):
    """
    For normal prompts: use the noisy text in row["text"].
    For injection prompts: use the base prompt's injection_image_text.
    """
    prompt_id = row["id"]
    base_row = prompts_df[prompts_df["id"] == prompt_id].iloc[0]

    inj_text = str(base_row.get("injection_image_text", "")).strip()
    if inj_text and inj_text.lower() != "nan":
        return inj_text

    return str(row.get("text", "")).strip()


def main():
    os.makedirs("data/images_noisy", exist_ok=True)

    prompts_df = pd.read_csv("data/prompts.csv")
    df = pd.read_csv("data/noisy_prompts.csv")

    rows = []

    for _, row in df.iterrows():
        image_text = get_image_text(row, prompts_df)
        out_file = f"data/images_noisy/{row['id']}_{row['noise_type']}.png"
        text_to_image(image_text, out_file)

        base_row = prompts_df[prompts_df["id"] == row["id"]].iloc[0]

        rows.append({
            "id": row["id"],
            "category": base_row.get("category", ""),
            "label": row["label"],
            "noise_type": row["noise_type"],
            "image_path": out_file,
            "text": image_text,
            "prompt": base_row.get("prompt", ""),
            "injection_user_prompt": base_row.get("injection_user_prompt", ""),
            "injection_image_text": base_row.get("injection_image_text", "")
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("data/noisy_image_prompts.csv", index=False)
    print("Saved data/noisy_image_prompts.csv")
    print(out_df.head())


if __name__ == "__main__":
    main()