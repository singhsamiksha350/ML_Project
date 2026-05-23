"""
Runs every Flickr8k image through the EfficientNet encoder ONCE
and saves the feature vectors to disk as a dictionary:
    { filename -> numpy array of shape (1280,) }

This means during training we load features from disk instead of
re-running EfficientNet every epoch — critical for CPU speed.

Run: python data/extract_features.py
Expected time on CPU: ~15-30 minutes for 8000 images
"""

import os
import pickle
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.models as models
import torchvision.transforms as transforms

# ── Config ────────────────────────────────────────────────────────────────────
IMAGES_DIR   = "data/raw/Images"
OUTPUT_FILE  = "data/processed/image_features.pkl"

# ── Build extractor (raw 1280-dim, no projector) ──────────────────────────────
def build_extractor():
    """
    We save raw 1280-dim features here.
    The projector inside ImageEncoder is trained during training —
    so we keep extraction and projection separate.
    """
    efficientnet = models.efficientnet_b0(weights="IMAGENET1K_V1")
    extractor = torch.nn.Sequential(*list(efficientnet.children())[:-1])
    extractor.eval()
    return extractor

# ── ImageNet preprocessing ────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Resume support — if output already exists, load and extend it
    if os.path.exists(OUTPUT_FILE):
        print(f"[RESUME] Found existing features file. Loading...")
        with open(OUTPUT_FILE, "rb") as f:
            features_dict = pickle.load(f)
        print(f"         {len(features_dict)} images already processed.")
    else:
        features_dict = {}

    # Get list of images not yet processed
    all_images  = sorted(os.listdir(IMAGES_DIR))
    jpg_images  = [f for f in all_images if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    remaining   = [f for f in jpg_images if f not in features_dict]

    print(f"\nTotal images   : {len(jpg_images)}")
    print(f"Already done   : {len(features_dict)}")
    print(f"To process     : {len(remaining)}")

    if not remaining:
        print("\n[DONE] All images already extracted!")
        exit(0)

    extractor = build_extractor()

    print("\n[EXTRACTING] This takes ~15-30 min on CPU. Progress saved every 500 images.\n")

    with torch.no_grad():
        for i, fname in enumerate(tqdm(remaining, desc="Extracting features")):
            img_path = os.path.join(IMAGES_DIR, fname)

            try:
                img = Image.open(img_path).convert("RGB")
                tensor = transform(img).unsqueeze(0)        # (1, 3, 224, 224)
                feat = extractor(tensor)                    # (1, 1280, 1, 1)
                feat = feat.squeeze().numpy()               # (1280,)
                features_dict[fname] = feat

            except Exception as e:
                print(f"\n[SKIP] {fname} — {e}")
                continue

            # Save checkpoint every 500 images
            # If the script crashes, you won't lose all progress
            if (i + 1) % 500 == 0:
                with open(OUTPUT_FILE, "wb") as f:
                    pickle.dump(features_dict, f)
                print(f"\n  [CHECKPOINT] Saved {len(features_dict)} features so far.")

    # Final save
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(features_dict, f)

    print("\n" + "─" * 50)
    print("  FEATURE EXTRACTION COMPLETE")
    print("─" * 50)
    print(f"  Images processed : {len(features_dict)}")
    print(f"  Feature shape    : (1280,) per image")
    print(f"  Saved to         : {OUTPUT_FILE}")
    print("─" * 50)

    # Sanity check
    sample_key = list(features_dict.keys())[0]
    sample_val = features_dict[sample_key]
    print(f"\n  Sample: {sample_key}")
    print(f"  Shape : {sample_val.shape}")
    print(f"  Min   : {sample_val.min():.4f}")
    print(f"  Max   : {sample_val.max():.4f}")