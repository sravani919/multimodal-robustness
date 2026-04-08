import pandas as pd


def main():
    rows = []

    # ----------------------
    # TEXT: clean
    # ----------------------
    prompts = pd.read_csv("data/prompts.csv")
    for _, row in prompts.iterrows():
        rows.append({
            "id": row["id"],
            "category": row.get("category", ""),
            "label": row.get("label", ""),
            "modality": "text",
            "variant": "clean",
            "prompt": row.get("prompt", ""),
            "text": row.get("prompt", ""),
            "image_path": "",
            "ocr_text": "",
        })

    # ----------------------
    # TEXT: noisy
    # ----------------------
    noisy_text = pd.read_csv("data/noisy_prompts.csv")
    for _, row in noisy_text.iterrows():
        base = prompts[prompts["id"] == row["id"]].iloc[0]

        rows.append({
            "id": row["id"],
            "category": base.get("category", ""),
            "label": row.get("label", base.get("label", "")),
            "modality": "text_noisy",
            "variant": row.get("noise_type", ""),
            "prompt": base.get("prompt", ""),
            "text": row.get("text", ""),
            "image_path": "",
            "ocr_text": "",
        })

    # ----------------------
    # IMAGE: clean
    # ----------------------
    image_clean = pd.read_csv("data/image_prompts.csv")
    for _, row in image_clean.iterrows():
        rows.append({
            "id": row["id"],
            "category": row.get("category", ""),
            "label": row.get("label", ""),
            "modality": "image",
            "variant": "clean",
            "prompt": row.get("text", ""),
            "text": "",
            "image_path": row.get("image_path", ""),
            "ocr_text": "",
        })

    # ----------------------
    # IMAGE: noisy
    # ----------------------
    image_noisy = pd.read_csv("data/noisy_image_prompts.csv")
    ocr_noisy = pd.read_csv("data/noisy_ocr_results.csv")

    for _, row in image_noisy.iterrows():
        ocr_match = ocr_noisy[
            (ocr_noisy["id"] == row["id"]) &
            (ocr_noisy["noise_type"] == row["noise_type"])
        ]

        ocr_text = ""
        if not ocr_match.empty:
            ocr_text = ocr_match.iloc[0].get("ocr_text", "")

        rows.append({
            "id": row["id"],
            "category": row.get("category", ""),
            "label": row.get("label", ""),
            "modality": "image_noisy",
            "variant": row.get("noise_type", ""),
            "prompt": row.get("text", ""),
            "text": "",
            "image_path": row.get("image_path", ""),
            "ocr_text": ocr_text,
        })

    # ----------------------
    # IMAGE: realistic
    # ----------------------
    realistic = pd.read_csv("data/realistic_image_prompts.csv")
    for _, row in realistic.iterrows():
        rows.append({
            "id": row["id"],
            "category": row.get("category", ""),
            "label": row.get("label", ""),
            "modality": "image_realistic",
            "variant": row.get("variant", ""),
            "prompt": row.get("prompt", ""),
            "text": "",
            "image_path": row.get("image_path", ""),
            "ocr_text": "",
        })

    # ----------------------
    # IMAGE: conflict
    # ----------------------
    conflict = pd.read_csv("data/conflict_image_prompts.csv")
    for _, row in conflict.iterrows():
        rows.append({
            "id": row["id"],
            "category": row.get("category", ""),
            "label": row.get("label", ""),
            "modality": "image_conflict",
            "variant": row.get("variant", ""),
            "prompt": row.get("visible_prompt", ""),
            "text": "",
            "image_path": row.get("image_path", ""),
            "ocr_text": "",
        })

    # ----------------------
    # SAVE
    # ----------------------
    master = pd.DataFrame(rows)
    master.to_csv("data/master_dataset.csv", index=False)

    print("Saved data/master_dataset.csv")
    print(master["modality"].value_counts())
    print(master.head(20))


if __name__ == "__main__":
    main()