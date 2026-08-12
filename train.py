import pickle
import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence
import torch.nn as nn
import torch.optim as optim

from models.encoder import ImageEncoder
from models.decoder import CaptionDecoder


# ── Load preprocessed data ────────────────────────────────────────────────────
with open("data/processed/train_pairs.pkl", "rb") as f:
    train_pairs = pickle.load(f)
with open("data/processed/val_pairs.pkl", "rb") as f:
    val_pairs = pickle.load(f)
with open("data/processed/word2idx.pkl", "rb") as f:
    word2idx = pickle.load(f)

# FIX 1: load real vocab size instead of hardcoding
vocab_size = len(word2idx)
print(f"Train size  : {len(train_pairs)}")
print(f"Val size    : {len(val_pairs)}")
print(f"Vocab size  : {vocab_size}")

# FIX 2: load pre-extracted features from disk (avoids re-running EfficientNet)
print("Loading image features from disk...")
with open("data/processed/image_features.pkl", "rb") as f:
    image_features = pickle.load(f)
print(f"Features loaded for {len(image_features)} images.")


# ── Dataset (uses cached features, not raw images) ────────────────────────────
class FlickrDataset(Dataset):
    def __init__(self, pairs, image_features):
        # Filter out any pairs whose image has no extracted feature
        self.pairs    = [(f, c) for f, c in pairs if f in image_features]
        self.features = image_features

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, caption = self.pairs[idx]
        # Feature is a numpy (1280,) array — convert to tensor
        feature = torch.tensor(self.features[img_name], dtype=torch.float32)
        caption = torch.tensor(caption, dtype=torch.long)
        return feature, caption


# ── Collate (no image loading, just stack tensors) ────────────────────────────
def collate_fn(batch):
    features, captions = zip(*batch)
    features = torch.stack(features, 0)          # (B, 1280)

    lengths  = [len(c) for c in captions]
    padded   = torch.zeros(len(captions), max(lengths), dtype=torch.long)
    for i, cap in enumerate(captions):
        padded[i, :len(cap)] = cap

    return features, padded, lengths


# ── DataLoader ────────────────────────────────────────────────────────────────
train_dataset = FlickrDataset(train_pairs, image_features)
val_dataset   = FlickrDataset(val_pairs,   image_features)

# FIX 3: smaller batch size for CPU; features are tiny so this is fast
train_loader = DataLoader(train_dataset, batch_size=64,
                          shuffle=True,  collate_fn=collate_fn)
val_loader   = DataLoader(val_dataset,   batch_size=64,
                          shuffle=False, collate_fn=collate_fn)


# ── Model setup ───────────────────────────────────────────────────────────────
device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
embed_dim  = 256
hidden_dim = 512

encoder = ImageEncoder(embed_dim).to(device)
decoder = CaptionDecoder(embed_dim, hidden_dim, vocab_size).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=word2idx["<PAD>"])
optimizer  = optim.Adam(
    list(decoder.parameters()) + list(encoder.projector.parameters()),
    lr=1e-4
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)


# ── Training loop ─────────────────────────────────────────────────────────────
num_epochs = 25
best_val_loss = float("inf")

for epoch in range(num_epochs):
    # ── Train ──
    encoder.train()
    decoder.train()
    train_loss = 0

    for feats, caps, lengths in train_loader:
        feats = feats.to(device)
        caps  = caps.to(device)

        # Project raw 1280-dim features → embed_dim via encoder projector
        img_embed = encoder.projector(feats)        # (B, embed_dim)

        outputs  = decoder(img_embed, caps, lengths)
        targets  = pack_padded_sequence(
            caps[:, 1:], [l - 1 for l in lengths],
            batch_first=True, enforce_sorted=False
        )[0]

        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=5.0)
        optimizer.step()
        train_loss += loss.item()

    # ── Validate ──
    encoder.eval()
    decoder.eval()
    val_loss = 0

    with torch.no_grad():
        for feats, caps, lengths in val_loader:
            feats    = feats.to(device)
            caps     = caps.to(device)
            img_embed = encoder.projector(feats)
            outputs  = decoder(img_embed, caps, lengths)
            targets  = pack_padded_sequence(
                caps[:, 1:], [l - 1 for l in lengths],
                batch_first=True, enforce_sorted=False
            )[0]
            val_loss += criterion(outputs, targets).item()

    avg_train = train_loss / len(train_loader)
    avg_val   = val_loss   / len(val_loader)
    scheduler.step(avg_val)

    print(f"Epoch [{epoch+1}/{num_epochs}]  "
          f"Train Loss: {avg_train:.4f}  |  Val Loss: {avg_val:.4f}")

    # Save best model
    if avg_val < best_val_loss:
        best_val_loss = avg_val
        os.makedirs("weights", exist_ok=True)
        torch.save({
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "word2idx": word2idx,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "vocab_size": vocab_size,
        }, "weights/best_model.pth")
        print(f"  --> Best model saved (val loss: {avg_val:.4f})")

print("\nTraining complete!")
