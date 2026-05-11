"""
CNN Encoder using pretrained EfficientNet-B0.
Strips the classification head and returns a 1280-dim feature vector per image.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=256):
        """
        Args:
            embed_dim: size to project image features down to.
                       Should match the decoder's embedding dimension.
        """
        super(ImageEncoder, self).__init__()

        # Load pretrained EfficientNet-B0
        efficientnet = models.efficientnet_b0(weights="IMAGENET1K_V1")

        # Remove the final classifier — we want features, not class scores
        # EfficientNet-B0 outputs 1280-dim after the adaptive avg pool
        self.backbone = nn.Sequential(*list(efficientnet.children())[:-1])

        # Project 1280 → embed_dim to match decoder input size
        self.projector = nn.Linear(1280, embed_dim)
        self.relu      = nn.ReLU()
        self.dropout   = nn.Dropout(0.3)

        # Freeze backbone weights — we only train the projector on CPU
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, images):
        """
        Args:
            images: tensor of shape (batch, 3, 224, 224)
        Returns:
            features: tensor of shape (batch, embed_dim)
        """
        with torch.no_grad():             # no gradients through frozen backbone
            features = self.backbone(images)   # (batch, 1280, 1, 1)

        features = features.squeeze(-1).squeeze(-1)   # (batch, 1280)
        features = self.projector(features)            # (batch, embed_dim)
        features = self.relu(features)
        features = self.dropout(features)
        return features


# ── Image transform (must match ImageNet preprocessing) ───────────────────────
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet mean
            std =[0.229, 0.224, 0.225]    # ImageNet std
        )
    ])


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    encoder = ImageEncoder(embed_dim=256)
    encoder.eval()

    dummy = torch.randn(4, 3, 224, 224)   # batch of 4 fake images
    out   = encoder(dummy)

    print(f"Input shape  : {dummy.shape}")
    print(f"Output shape : {out.shape}")
    print(f"Expected     : (4, 256)")
    print("Encoder OK!" if out.shape == (4, 256) else "Something is wrong!")