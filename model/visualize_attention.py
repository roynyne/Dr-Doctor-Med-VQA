import matplotlib.pyplot as plt
import torch
import numpy as np
import torchvision.transforms.functional as F
from PIL import Image

def visualize_image_attention(image_tensor, attention_map, question="", answer="", save_path=None):
    """
    image_tensor: torch.Tensor of shape (1, 224, 224)
    attention_map: torch.Tensor of shape (7, 7) or (14, 14)
    question: str
    answer: str
    """
    image_np = image_tensor.squeeze().detach().cpu().numpy()
    attn_np = attention_map.detach().cpu().numpy()

    # Resize attention map to image size
    attn_resized = F.resize(Image.fromarray(attn_np), [224, 224], interpolation=Image.BILINEAR)
    attn_resized = np.array(attn_resized)

    # Normalize
    attn_resized = (attn_resized - attn_resized.min()) / (attn_resized.max() - attn_resized.min() + 1e-8)

    # Plot image + attention
    
    plt.figure(figsize=(6, 6))
    plt.imshow(image_np, cmap="gray")
    plt.imshow(attn_resized, cmap="jet", alpha=0.5)
    plt.axis("off")

    # Add text
    title_text = f"Q: {question}\nPredicted: {answer}"
    plt.title(title_text, fontsize=10)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()