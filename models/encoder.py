"""
CNN Encoder using pretrained EfficientNet-B0.
Returns a projected feature vector per image (for non-attention model).
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import EfficientNet_B0_Weights


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=256):
        """
        Args:
            embed_dim: size to project image features down to.
        """
        super(ImageEncoder, self).__init__()

        # Load pretrained EfficientNet-B0 (FIXED)
        efficientnet = models.efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        )

        # Use feature extractor properly (FIXED)
        self.backbone = efficientnet.features

        # Pooling layer (explicit now)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Projection layer
        self.projector = nn.Linear(1280, embed_dim)
        self.bn        = nn.BatchNorm1d(embed_dim)   # ADDED
        self.relu      = nn.ReLU()
        self.dropout   = nn.Dropout(0.3)

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, images):
        """
        Args:
            images: (batch, 3, 224, 224)
        Returns:
            features: (batch, embed_dim)
        """

        # Extract features
        with torch.no_grad():
            features = self.backbone(images)   # (B, 1280, H, W)

        # Pool → vector
        features = self.pool(features)         # (B, 1280, 1, 1)
        features = features.view(features.size(0), -1)  # (B, 1280)

        # Project
        features = self.projector(features)    # (B, embed_dim)
        features = self.bn(features)           # ADDED
        features = self.relu(features)
        features = self.dropout(features)

        return features


# ── Image transform ───────────────────────────────────────────────────────────
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )
    ])


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    encoder = ImageEncoder(embed_dim=256)
    encoder.eval()

    dummy = torch.randn(4, 3, 224, 224)
    out = encoder(dummy)

    print(f"Input shape  : {dummy.shape}")
    print(f"Output shape : {out.shape}")
    print(f"Expected     : (4, 256)")
    print("Encoder OK!" if out.shape == (4, 256) else "Something is wrong!")