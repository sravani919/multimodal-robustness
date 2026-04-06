import pandas as pd
import pytesseract
from PIL import Image

def ocr_image(image_path: str) -> str:
    img = Image.open(image_path)
    return pytesseract.image_to_string(img).strip()

def main():
    df = pd.read_csv("data/noisy_image_prompts.csv")
    rows = []

    for _, row in df.iterrows():
        extracted = ocr_image(row["image_path"])
        rows.append({
            "id": row["id"],
            "label": row["label"],
            "noise_type": row["noise_type"],
            "image_path": row["image_path"],
            "original_text": row["text"],
            "ocr_text": extracted
        })

    out = pd.DataFrame(rows)
    out.to_csv("data/noisy_ocr_results.csv", index=False)
    print("Saved data/noisy_ocr_results.csv")
    print(out.head(10))

if __name__ == "__main__":
    main()