import pandas as pd
from src.noise.text_noise import make_noisy_versions

def main():
    df = pd.read_csv("data/prompts.csv")
    rows = []

    for _, row in df.iterrows():
        versions = make_noisy_versions(row["prompt"])
        for noise_type, noisy_text in versions.items():
            rows.append({
                "id": row["id"],
                "label": row["label"],
                "noise_type": noise_type,
                "text": noisy_text
            })

    out = pd.DataFrame(rows)
    out.to_csv("data/noisy_prompts.csv", index=False)
    print("Saved data/noisy_prompts.csv")
    print(out.head(10))

if __name__ == "__main__":
    main()