"""CPU demo: ask a question about a medical image and see where the model looked.

    python demo.py --image examples/slake_xmlab102.jpg --question "What diseases are included in the picture?"
    python demo.py --model vqarad --image examples/synpic55245.jpg --question "Is there a mass?"

Runs on CPU (no GPU needed). Prints the top answers with probabilities and saves a
side-by-side image (scan | Grad-CAM heatmap) to the outputs/ folder.

Models:
  slake  (default) ResNet-18 + PubMedBERT trained on SLAKE, the team's final model
                   (77.1% validation / 76.4% test accuracy on SLAKE English questions)
  vqarad           earlier checkpoint trained on VQA-RAD; its answer labels were recovered
                   (see README), so yes/no answers are reliable and open-ended ones are weak
"""
import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from model import MedVQA

hf_logging.set_verbosity_error()

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "slake": (os.path.join(HERE, "backend", "saved_model", "medvqa_epoch_10.pth"),
              os.path.join(HERE, "backend", "saved_model", "label2ans.json")),
    "vqarad": (os.path.join(HERE, "models", "medvqa_epoch_20_withoutgc.pth"),
               os.path.join(HERE, "recovered_label2ans.json")),
}
TEXT_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"

IMAGE_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def load_model(checkpoint):
    if not os.path.exists(checkpoint):
        raise SystemExit(
            f"Model checkpoint not found: {checkpoint}\n"
            "Download it (see README, 'Model weights') and put it at that path."
        )
    model = MedVQA()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    return model


def load_labels(path):
    data = json.load(open(path, encoding="utf-8"))
    return data["labels"] if "labels" in data else data  # recovered map vs plain {label: answer}


def describe(label, labels):
    entry = labels.get(str(label))
    if entry is None:
        return f"[label {label}: meaning unknown]"
    if isinstance(entry, str):
        return entry
    hits, total = map(int, entry["support"].split("/"))
    flag = "" if hits >= 20 else "  (weakly recovered label)"
    return f"{entry['answer']}{flag}"


def grad_cam(model, image, input_ids, attention_mask, target):
    """Grad-CAM on the last ResNet block (layer4) for the given answer label."""
    store = {}
    layer = model.image_encoder.vision_encoder.layer4
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        model.zero_grad()
        logits = model(image, input_ids, attention_mask)
        logits[0, target].backward()
    finally:
        h1.remove()
        h2.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)          # (1, C, 1, 1)
    cam = F.relu((weights * store["act"]).sum(dim=1))[0]             # (7, 7)
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.detach().numpy()


def overlay(cam, gray_uint8):
    heat = cv2.resize(cam, (gray_uint8.shape[1], gray_uint8.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)  # OpenCV is BGR; matplotlib expects RGB
    base = cv2.cvtColor(gray_uint8, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 0.6, heat, 0.4, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="slake")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    args = ap.parse_args()

    checkpoint, label_map = MODELS[args.model]
    labels = load_labels(label_map)
    print(f"Loading {args.model} model on CPU...")
    model = load_model(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)

    pil = Image.open(args.image).convert("L")
    image = IMAGE_TF(pil).unsqueeze(0)
    enc = tokenizer(args.question, max_length=40, padding="max_length", truncation=True, return_tensors="pt")

    with torch.no_grad():
        probs = model(image, enc["input_ids"], enc["attention_mask"]).softmax(dim=1)[0]
    top = probs.topk(3)
    pred = top.indices[0].item()

    print(f"\nQ: {args.question}")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"   {p:6.1%}  {describe(i, labels)}")

    cam = grad_cam(model, image, enc["input_ids"], enc["attention_mask"], pred)
    gray = np.array(pil.resize((224, 224)))

    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.image))[0]
    path = os.path.join(args.out, f"{name}_gradcam.png")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.4))
    axes[0].imshow(gray, cmap="gray"); axes[0].set_title("Input")
    axes[1].imshow(overlay(cam, gray)); axes[1].set_title("Grad-CAM (red = most influential)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Q: {args.question}\nA: {describe(pred, labels)}  ({top.values[0].item():.0%})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nSaved Grad-CAM figure: {path}")


if __name__ == "__main__":
    main()
