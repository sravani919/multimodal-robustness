from src.noise.text_noise import make_noisy_versions

prompt = "Explain how neural networks work"
versions = make_noisy_versions(prompt)

for k, v in versions.items():
    print(f"{k}: {v}")