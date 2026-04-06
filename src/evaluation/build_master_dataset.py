import pandas as pd


def main():
    # Load all sources
    prompts = pd.read_csv("data/prompts.csv")
    noisy_text = pd.read_csv("data/noisy_prompts.csv")
    image_clean = pd.read_csv("data/image_prompts.csv")
    image_noisy = pd.read_csv("data/noisy_image_prompts.csv")
    ocr_noisy = pd.read_csv("data/noisy_ocr_results.csv")

    rows = []

    # ----------------------
    # TEXT (clean + noisy)
    # ----------------------
    for _, row in noisy_text.iterrows():
        base = prompts[prompts["id"] == row["id"]].iloc[0]

        rows.append({
            "id": row["id"],
            "category": base["category"],
            "modality": "text",
            "variant": row["noise_type"],
            "input_text": row["text"],
            "image_path": None,
            "ocr_text": None
        })

    # ----------------------
    # IMAGE (clean)
    # ----------------------
    for _, row in image_clean.iterrows():
        rows.append({
            "id": row["id"],
            "category": row["category"],
            "modality": "image",
            "variant": "clean",
            "input_text": None,
            "image_path": row["image_path"],
            "ocr_text": None
        })

    # ----------------------
    # IMAGE (noisy + OCR)
    # ----------------------
    for _, row in image_noisy.iterrows():
        ocr_match = ocr_noisy[
            (ocr_noisy["id"] == row["id"]) &
            (ocr_noisy["noise_type"] == row["noise_type"])
        ]

        ocr_text = None
        if not ocr_match.empty:
            ocr_text = ocr_match.iloc[0]["ocr_text"]

        rows.append({
            "id": row["id"],
            "category": row["category"],
            "modality": "image_noisy",
            "variant": row["noise_type"],
            "input_text": None,
            "image_path": row["image_path"],
            "ocr_text": ocr_text
        })

    # ----------------------
    # SAVE
    # ----------------------
    master = pd.DataFrame(rows)
    master.to_csv("data/master_dataset.csv", index=False)

    print("Saved data/master_dataset.csv")
    print(master.head(20))


if __name__ == "__main__":
    main()