import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt

def generate_gradcam(model, image_tensor, input_ids, attention_mask, target_layer, class_idx=None):
    model.eval()
    
    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_backward_hook(backward_hook)

    image_tensor.requires_grad = True

    # Forward
    image_feat, conv_output = model.image_encoder(image_tensor)
    text_feat = model.text_encoder(input_ids, attention_mask)
    fused_feat = model.fusion_model(image_feat, text_feat)
    logits = model.classification_layer(fused_feat)

    if class_idx is None:
        class_idx = torch.argmax(logits)

    # Backward
    model.zero_grad()
    logits[0, class_idx].backward()

    # Get gradients & activations
    grads_val = gradients[0].cpu().data.numpy()[0]        # (512, 7, 7)
    activations_val = activations[0].cpu().data.numpy()[0] # (512, 7, 7)

    # Global average pooling of gradients
    weights = np.mean(grads_val, axis=(1, 2))  # (512,)
    cam = np.zeros(activations_val.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * activations_val[i]

    # Normalize CAM
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    handle_fwd.remove()
    handle_bwd.remove()

    return cam  # numpy array (224, 224)