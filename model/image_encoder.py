import torch
import torch.nn as nn
from torchvision import models

# Image Encoder (VGG16)
class ImageEncoder(nn.Module):
    def __init__(self, feat_dim=512):
        super(ImageEncoder, self).__init__()
        base = models.vgg16(weights=models.VGG16_Weights.DEFAULT)

        # Modify first conv layer to accept grayscale input
        base.features[0] = nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))

        # Save full convolutional feature extractor
        self.features = base.features  # (B, 512, 7, 7)

        # Pool and projection layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.img_feat = nn.Linear(512, feat_dim)

    def forward(self, x):
        conv_output = self.features(x)                           # (B, 512, 7, 7)
        pooled = self.avgpool(conv_output).view(x.size(0), -1)   # (B, 512)
        out = self.img_feat(pooled)                              # (B, feat_dim)
        return out, conv_output  # Return both for Grad-CAM use

# Test script
if __name__ == '__main__':
    test_input = torch.randn(2, 1, 224, 224)
    model = ImageEncoder()
    feat, conv_out = model(test_input)
    print("Feature vector shape:", feat.shape)        # Should be (2, 512)
    print("Conv feature map shape:", conv_out.shape)  # Should be (2, 512, 7, 7)