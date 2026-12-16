import os
import matplotlib.pyplot as plt
from tqdm import tqdm
from model.gradcam import GradCAM

def generate_gradcam_batch(model, dataset, label2ans, save_dir=None, device='cpu', num_samples=10):
    model.eval()
    cam = GradCAM(model, model.image_encoder.vision_encoder.layer4)

    os.makedirs(save_dir, exist_ok=True) if save_dir else None

    for idx in tqdm(range(min(num_samples, len(dataset))), desc="Generating Grad-CAM"):
        sample = dataset[idx]

        # Prepare input tensors
        image = sample["image"].unsqueeze(0).to(device)
        input_ids = sample["question_ids"].unsqueeze(0).to(device)
        attention_mask = sample["question_mask"].unsqueeze(0).to(device)
        true_label_id = sample["answer_label"].item()

        # Forward + Grad-CAM
        output = model(image, input_ids, attention_mask)
        pred_label_id = output.argmax(dim=1).item()

        heatmap = cam.generate_cam(image, input_ids, attention_mask)
        overlay = cam.overlay_heatmap_on_image(heatmap, image[0].cpu())

        # Decode prediction and GT
        pred_text = label2ans.get(pred_label_id, "[Unknown]")
        true_text = label2ans.get(true_label_id, "[Unknown]")

        # Plot
        plt.figure(figsize=(4, 4))
        plt.imshow(overlay)
        plt.title(f"Pred: {pred_text}\nGT: {true_text}", fontsize=9)
        plt.axis("off")

        # Save or show
        if save_dir:
            out_path = os.path.join(save_dir, f"sample_{idx}_pred_{pred_text.replace(' ', '_')}.png")
            plt.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
            plt.close()
        else:
            plt.show()
