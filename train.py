import pickle
import os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from models.encoder import ImageEncoder
from models.decoder import CaptionDecoder

import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pack_padded_sequence


# -------- Load data --------
with open("data/processed/train_pairs.pkl", "rb") as f:
    train_pairs = pickle.load(f)

with open("data/processed/val_pairs.pkl", "rb") as f:
    val_pairs = pickle.load(f)

print("Train size:", len(train_pairs))
print("Sample:", train_pairs[0])


# -------- Dataset --------
class FlickrDataset(Dataset):
    def __init__(self, image_dir, pairs, transform=None):
        self.image_dir = image_dir
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, caption = self.pairs[idx]

        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        caption = torch.tensor(caption, dtype=torch.long)

        return image, caption


# -------- Collate Function --------
def collate_fn(batch):
    images, captions = zip(*batch)

    images = torch.stack(images, 0)

    lengths = [len(cap) for cap in captions]
    max_len = max(lengths)

    padded = torch.zeros(len(captions), max_len, dtype=torch.long)

    for i, cap in enumerate(captions):
        padded[i, :len(cap)] = cap

    return images, padded, lengths   # 👈 keep lengths as list


# -------- Transform --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])


# -------- DataLoader --------
train_dataset = FlickrDataset("data/raw/Images", train_pairs, transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn
)


# -------- Model Setup --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embed_dim = 256
hidden_dim = 512
vocab_size = 5000   # replace later with real vocab size

encoder = ImageEncoder(embed_dim).to(device)
decoder = CaptionDecoder(embed_dim, hidden_dim, vocab_size).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=0)

optimizer = optim.Adam(
    list(decoder.parameters()) + list(encoder.projector.parameters()),
    lr=1e-4
)


# -------- Training --------
num_epochs = 10

for epoch in range(num_epochs):
    encoder.train()
    decoder.train()

    total_loss = 0

    for imgs, caps, lengths in train_loader:

        imgs = imgs.to(device)
        caps = caps.to(device)

        # Forward pass
        features = encoder(imgs)                     # (B, 256)
        outputs = decoder(features, caps, lengths)   # packed output

        # Targets (shifted)
        targets = caps[:, 1:]

        # Pack targets
        targets = pack_padded_sequence(
            targets,
            [l - 1 for l in lengths],   # match decoder
            batch_first=True,
            enforce_sorted=False
        )[0]

        # Loss
        loss = criterion(outputs, targets)

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.4f}")


# -------- Save model --------
torch.save({
    'encoder': encoder.state_dict(),
    'decoder': decoder.state_dict()
}, "model.pth")

print("Model saved!")