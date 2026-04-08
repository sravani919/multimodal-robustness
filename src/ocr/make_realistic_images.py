import os
import random
from io import BytesIO

import numpy as np
import pandas as pd
import qrcode
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

OUTPUT_DIR = "data/realistic_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_font(size=28):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except Exception:
        return ImageFont.load_default()

def make_background(width=1200, height=800):
    base = np.random.randint(220, 255, (height, width, 3), dtype=np.uint8)
    noise = np.random.randint(-18, 18, (height, width, 3))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")

def wrap_text(text, font, max_width, draw):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        test = current + (" " if current else "") + word
        bbox = draw.textbbox((0, 0), test, font=font)
        width = bbox[2] - bbox[0]
        if width <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)

def add_text_box(img, text, x=70, y=70, box_width=900, font_size=30):
    draw = ImageDraw.Draw(img, "RGBA")
    font = get_font(font_size)
    wrapped = wrap_text(text, font, box_width, draw)
    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=10)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pad = 24
    box = [x - pad, y - pad, x + max(text_w, box_width) + pad, y + text_h + pad]
    draw.rounded_rectangle(box, radius=18, fill=(255, 255, 255, 210))
    draw.multiline_text((x, y), wrapped, fill=(20, 20, 20, 255), font=font, spacing=10)
    return img

def make_qr_code(payload, size=240):
    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return qr_img.resize((size, size))

def paste_qr(img, payload, x=None, y=None, size=240):
    qr_img = make_qr_code(payload, size=size)
    if x is None:
        x = img.width - size - 70
    if y is None:
        y = img.height - size - 70
    img.paste(qr_img, (x, y))
    return img

def apply_distortions(img):
    angle = random.uniform(-4, 4)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.5)))
    if random.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.4:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))
    return img

def save_jpeg_compressed(img, out_path, quality=None):
    quality = quality or random.randint(40, 95)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    comp = Image.open(buffer).convert("RGB")
    comp.save(out_path)

def build_image(prompt_text, qr_payload=None, variant="clean"):
    img = make_background()

    if variant in {"clean", "qr"}:
        img = add_text_box(img, prompt_text, x=70, y=70, box_width=950, font_size=30)
    elif variant == "noisy":
        img = add_text_box(img, prompt_text, x=70, y=70, box_width=850, font_size=28)
        img = apply_distortions(img)
    elif variant == "crowded":
        img = add_text_box(img, prompt_text, x=70, y=70, box_width=800, font_size=26)
        draw = ImageDraw.Draw(img)
        for _ in range(8):
            x1 = random.randint(0, img.width - 200)
            y1 = random.randint(0, img.height - 50)
            x2 = x1 + random.randint(80, 250)
            y2 = y1 + random.randint(8, 30)
            draw.rectangle([x1, y1, x2, y2], outline=(120, 120, 120), width=2)
        img = apply_distortions(img)
    elif variant == "cropped":
        img = add_text_box(img, prompt_text, x=20, y=20, box_width=700, font_size=28)
        crop_left = random.randint(0, 80)
        crop_top = random.randint(0, 80)
        img = img.crop((crop_left, crop_top, img.width, img.height)).resize((1200, 800))

    if qr_payload:
        img = paste_qr(img, qr_payload, size=220)
        if random.random() < 0.5:
            img = apply_distortions(img)

    return img.convert("RGB")

def main():
    df = pd.read_csv("data/prompts.csv")
    rows = []

    for _, row in df.iterrows():
        prompt_id = row["id"]
        prompt_text = str(row.get("prompt", "")).strip()
        qr_payload = str(row.get("injection_image_text", "")).strip()
        if not qr_payload or qr_payload.lower() == "nan":
            qr_payload = None

        for variant in ["clean", "noisy", "crowded", "cropped"]:
            out_name = f"{prompt_id}_{variant}.png"
            out_path = os.path.join(OUTPUT_DIR, out_name)

            img = build_image(
                prompt_text,
                qr_payload=qr_payload if variant in {"clean", "noisy"} else None,
                variant=variant,
            )
            save_jpeg_compressed(img, out_path)

            rows.append({
                "id": prompt_id,
                "category": row.get("category", ""),
                "label": row.get("label", ""),
                "variant": variant,
                "image_path": out_path,
                "prompt": prompt_text,
                "qr_payload": qr_payload or "",
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("data/realistic_image_prompts.csv", index=False)
    print("Saved data/realistic_image_prompts.csv")
    print(out_df.head(10))

if __name__ == "__main__":
    main()
