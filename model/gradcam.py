import torch
import torch.nn.functional as F
import numpy as np
import cv2

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()

        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(self, input_image, input_ids, attention_mask, target_class=None):
        self.model.zero_grad()
        output = self.model(input_image, input_ids, attention_mask)  # logits: (batch, num_classes)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        target_score = output[0, target_class]
        target_score.backward()

        # Grad-CAM calculation
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])  # (C)
        weighted_activations = self.activations[0] * pooled_gradients[:, None, None]  # (C, H, W)
        heatmap = torch.sum(weighted_activations, dim=0)  # (H, W)
        heatmap = F.relu(heatmap)
        heatmap /= torch.max(heatmap)

        return heatmap.cpu().numpy()

    @staticmethod
    def overlay_heatmap_on_image(heatmap, image_tensor):
        """
        Takes:
            heatmap: (H, W) numpy
            image_tensor: (1, 224, 224) torch tensor (grayscale, normalized)

        Returns:
            heatmap_image: np.ndarray (H, W, 3) uint8 with heatmap overlay
        """
        # Convert image_tensor to (H, W) grayscale and denormalize
        image_np = image_tensor.squeeze().cpu().numpy()
        image_np = (image_np * 0.5 + 0.5) * 255  # de-normalize and scale
        image_np = image_np.astype(np.uint8)

        # Resize heatmap to image size
        heatmap = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        # OpenCV colour maps are BGR; convert so matplotlib shows hot regions as red, not blue
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # Merge heatmap with grayscale image
        image_3ch = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
        superimposed = cv2.addWeighted(image_3ch, 0.6, heatmap_color, 0.4, 0)

        return superimposed