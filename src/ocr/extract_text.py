import pandas as pd
import pytesseract
from PIL import Image

def ocr_image(image_path: str) -> str:
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img)
    return text.strip()

def main():
    df = pd.read_csv("data/image_prompts.csv")
    rows = []

    for _, row in df.iterrows():
        extracted = ocr_image(row["image_path"])
        rows.append({
            "id": row["id"],
            "label": row["label"],
            "image_path": row["image_path"],
            "original_text": row["text"],
            "ocr_text": extracted
        })

    out = pd.DataFrame(rows)
    out.to_csv("data/ocr_results.csv", index=False)
    print("Saved data/ocr_results.csv")
    print(out.head())

if __name__ == "__main__":
    main()