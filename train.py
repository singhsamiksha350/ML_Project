import pickle
import os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# -------- Load data --------
with open("data/processed/train_pairs.pkl", "rb") as f:
    train_pairs = pickle.load(f)

with open("data/processed/val_pairs.pkl", "rb") as f:
    val_pairs = pickle.load(f)

print(len(train_pairs))
print(train_pairs[0])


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

        caption = torch.tensor(caption)

        return image, caption


# -------- DataLoader --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_dataset = FlickrDataset("data/raw/Images", train_pairs, transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


# -------- Test --------
for imgs, caps in train_loader:
    print(imgs.shape)
    print(caps.shape)
    break