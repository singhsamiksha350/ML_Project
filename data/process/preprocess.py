"""
Preprocesses Flickr8k dataset:
  - Loads captions.txt
  - Cleans and tokenizes captions
  - Builds vocabulary
  - Encodes captions to token index lists
  - Splits into train/val sets
  - Saves everything to data/processed/

Run: python data/preprocess.py
"""

import os
import re
import pickle
import random
from collections import Counter

# ── Config ────────────────────────────────────────────────────────────────────
CAPTIONS_FILE   = "data/raw/captions.txt"
IMAGES_DIR      = "data/raw/Images"
OUTPUT_DIR      = "data/processed"
MIN_WORD_FREQ   = 3     # words below this frequency become <UNK>
MAX_CAPTION_LEN = 35    # shorter than COCO since Flickr8k captions are briefer
TRAIN_SPLIT     = 0.85  # 85% train, 15% val
RANDOM_SEED     = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(RANDOM_SEED)


# ── 1. Load captions.txt ──────────────────────────────────────────────────────
def load_captions(path):
    """
    Flickr8k captions.txt format:
        image,caption
        1000268201_693b08cb0e.jpg,A child in a pink dress...
        1000268201_693b08cb0e.jpg,A girl going into a wooden building...
    Returns dict: { filename -> [caption1, caption2, ...] }
    """
    img_to_captions = {}

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Skip header line ("image,caption")
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue

        # Split only on FIRST comma — captions can contain commas too
        parts = line.split(",", 1)
        if len(parts) != 2:
            continue

        filename, caption = parts[0].strip(), parts[1].strip()

        # Only keep images that actually exist on disk
        if not os.path.exists(os.path.join(IMAGES_DIR, filename)):
            continue

        if filename not in img_to_captions:
            img_to_captions[filename] = []
        img_to_captions[filename].append(caption)

    return img_to_captions


# ── 2. Clean a single caption ─────────────────────────────────────────────────
def clean_caption(caption):
    caption = caption.lower()
    caption = re.sub(r"[^a-z0-9\s]", "", caption)   # remove punctuation
    caption = re.sub(r"\s+", " ", caption).strip()   # collapse whitespace
    return caption


# ── 3. Build vocabulary ───────────────────────────────────────────────────────
def build_vocab(all_captions, min_freq):
    counter = Counter(
        word
        for caption in all_captions
        for word in caption.split()
    )

    # Special tokens always at fixed indices
    # <PAD>=0, <START>=1, <END>=2, <UNK>=3
    vocab = ["<PAD>", "<START>", "<END>", "<UNK>"]
    vocab += sorted([w for w, freq in counter.items() if freq >= min_freq])

    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word


# ── 4. Encode caption → list of token indices ─────────────────────────────────
def encode_caption(caption, word2idx, max_len):
    tokens = caption.split()[: max_len - 2]   # -2 for <START> and <END>
    indices = (
        [word2idx["<START>"]]
        + [word2idx.get(w, word2idx["<UNK>"]) for w in tokens]
        + [word2idx["<END>"]]
    )
    # Pad to max_len
    pad_len = max_len - len(indices)
    indices += [word2idx["<PAD>"]] * pad_len
    return indices


# ── 5. Train / Val split ──────────────────────────────────────────────────────
def split_dataset(img_to_captions, train_ratio):
    """
    Split at IMAGE level (not caption level) so the same image
    never appears in both train and val.
    """
    all_images = list(img_to_captions.keys())
    random.shuffle(all_images)

    split_idx   = int(len(all_images) * train_ratio)
    train_imgs  = set(all_images[:split_idx])
    val_imgs    = set(all_images[split_idx:])
    return train_imgs, val_imgs


# ── 6. Build final (filename, encoded_caption) pairs ─────────────────────────
def build_pairs(img_set, img_to_captions, word2idx, max_len):
    pairs = []
    for fname in img_set:
        for cap in img_to_captions[fname]:
            encoded = encode_caption(cap, word2idx, max_len)
            pairs.append((fname, encoded))
    return pairs


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Step 1 — Load
    print("[1/5] Loading captions.txt ...")
    img_to_captions = load_captions(CAPTIONS_FILE)
    print(f"       {len(img_to_captions)} images loaded.")

    # Step 2 — Clean
    print("[2/5] Cleaning captions ...")
    img_to_clean = {}
    all_clean = []
    for fname, captions in img_to_captions.items():
        cleaned = [clean_caption(c) for c in captions]
        img_to_clean[fname] = cleaned
        all_clean.extend(cleaned)
    print(f"       {len(all_clean)} total captions cleaned.")

    # Step 3 — Vocabulary
    print("[3/5] Building vocabulary ...")
    word2idx, idx2word = build_vocab(all_clean, MIN_WORD_FREQ)
    print(f"       Vocabulary size: {len(word2idx)} words")

    # Step 4 — Split
    print("[4/5] Splitting into train/val ...")
    train_imgs, val_imgs = split_dataset(img_to_clean, TRAIN_SPLIT)
    print(f"       Train images : {len(train_imgs)}")
    print(f"       Val images   : {len(val_imgs)}")

    # Step 5 — Encode & Save
    print("[5/5] Encoding captions and saving ...")
    train_pairs = build_pairs(train_imgs, img_to_clean, word2idx, MAX_CAPTION_LEN)
    val_pairs   = build_pairs(val_imgs,   img_to_clean, word2idx, MAX_CAPTION_LEN)

    with open(os.path.join(OUTPUT_DIR, "train_pairs.pkl"), "wb") as f:
        pickle.dump(train_pairs, f)
    with open(os.path.join(OUTPUT_DIR, "val_pairs.pkl"), "wb") as f:
        pickle.dump(val_pairs, f)
    with open(os.path.join(OUTPUT_DIR, "word2idx.pkl"), "wb") as f:
        pickle.dump(word2idx, f)
    with open(os.path.join(OUTPUT_DIR, "idx2word.pkl"), "wb") as f:
        pickle.dump(idx2word, f)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("  PREPROCESSING COMPLETE")
    print("─" * 50)
    print(f"  Vocabulary size  : {len(word2idx)} words")
    print(f"  Train pairs      : {len(train_pairs)}")
    print(f"  Val pairs        : {len(val_pairs)}")
    print(f"  Max caption len  : {MAX_CAPTION_LEN} tokens")
    print(f"  Output folder    : {OUTPUT_DIR}/")
    print("─" * 50)

    # ── Sanity check — print 3 sample pairs ───────────────────────────────────
    print("\n  Sample training pairs:")
    for fname, encoded in train_pairs[:3]:
        # Decode back to words to verify correctness
        words = [idx2word[i] for i in encoded if i != word2idx["<PAD>"]]
        print(f"  {fname}")
        print(f"    → {' '.join(words)}")
        print()