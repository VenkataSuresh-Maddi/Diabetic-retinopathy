"""RetinaFusion network as defined in the APTOS training notebooks."""

import torch
from torch import nn
from torchvision import models


class CBAM(nn.Module):
    """Apply channel attention, then spatial attention, to a feature map."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = channels // reduction
        # Keep these attribute names identical to the checkpoint keys.
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, features):
        # Pool across spatial dimensions to compute per-channel weights.
        avg_channels = features.mean(dim=(2, 3), keepdim=True)
        max_channels = features.amax(dim=(2, 3), keepdim=True)
        channel_weights = torch.sigmoid(
            self.channel_mlp(avg_channels) + self.channel_mlp(max_channels)
        )
        features = features * channel_weights

        # Pool across channels to compute a weight for each spatial location.
        avg_map = features.mean(dim=1, keepdim=True)
        max_map = features.amax(dim=1, keepdim=True)
        spatial_input = torch.cat([avg_map, max_map], dim=1)
        return features * torch.sigmoid(self.spatial_conv(spatial_input))


class RetinaFusion(nn.Module):
    """Fuse EfficientNet-B0 and DenseNet-121 features into five DR grade logits."""

    def __init__(self):
        super().__init__()
        # The checkpoint supplies all weights, so startup needs no weight downloads.
        self.efficientnet = models.efficientnet_b0(weights=None).features
        self.densenet = models.densenet121(weights=None).features
        self.eff_attention = CBAM(1280)
        self.dense_attention = CBAM(1024)
        self.head = nn.Sequential(
            nn.BatchNorm1d(2304),
            nn.Dropout(0.4),
            nn.Linear(2304, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 5),
        )

    def forward(self, images):
        # Apply attention, average over height and width, then merge both branches.
        eff = self.eff_attention(self.efficientnet(images)).mean(dim=(2, 3))
        dense = self.dense_attention(self.densenet(images).relu()).mean(dim=(2, 3))
        return self.head(torch.cat([eff, dense], dim=1))
