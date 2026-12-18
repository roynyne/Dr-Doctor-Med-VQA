# Med-VQA: Medical Visual Question Answering with Grad-CAM Explanations

Ask a natural-language question about a radiology image (CT, MRI, X-ray) and get an answer, plus a heatmap
showing which part of the image drove that answer.

Built as the **UTS 36105 iLab Capstone** (Autumn 2025) by a four-person team. The model became the core of
*Dr Doctor*, a web app prototype for AI-assisted radiology question answering.

![Grad-CAM example](docs/synpic59356_gradcam.png)

> Research prototype for education only. Not for clinical use.

## How it works

```
 image ──► ResNet-18 (grayscale input) ──► 512-d ─┐
                                                  ├─► concat ─► FC + BatchNorm + ReLU ─► classifier (557 answers)
 question ──► PubMedBERT [CLS] ──► 512-d ─────────┘
                                                  └─► Grad-CAM on ResNet layer4 ─► heatmap overlay
```

The team's diagram of the baseline model. The final model keeps this design but swaps VGG-16 for ResNet-18:

![Baseline architecture: VGG-16 and PubMedBERT features concatenated, then a dense layer picks the answer](docs/architecture_baseline_vgg16.png)

| Part | Code |
|---|---|
| Image encoder: ResNet-18, first conv adapted to 1-channel scans | [model/image_encoder.py](model/image_encoder.py) |
| Question encoder: PubMedBERT (biomedical BERT) | [model/text_encoder.py](model/text_encoder.py) |
| Fusion and answer classifier | [model/fusionLayer.py](model/fusionLayer.py), [model/med_vqa.py](model/med_vqa.py) |
| Grad-CAM explanations | [model/gradcam.py](model/gradcam.py), [demo.py](demo.py) |
| Data pipelines (VQA-RAD, SLAKE) | [data_pipeline/](data_pipeline) |
| Training loop | [train.py](train.py) |
| Vision-language model experiment (Florence-2) | [model/vlm.py](model/vlm.py) |

## Results (from the final report)

Validation accuracy on the SLAKE dataset:

| Model | Accuracy |
|---|---|
| VGG-16 + BERT (baseline) | 76.64% |
| **ResNet-18 + PubMedBERT, concatenation fusion (selected)** | **77.97%** |
| ResNet-18 + soft-attention fusion | 75.50% |
| ResNet-50 + multi-head attention | ~17–18% (did not converge) |

Training curves from the team's experiment logs (10 epochs). Both concatenation models learn steadily, while the
multi-head-attention runs stay flat below 20% accuracy:

<p>
  <img src="docs/training_accuracy_curves.png" alt="Training accuracy per epoch for four model variants" width="49%">
  <img src="docs/training_loss_curves.png" alt="Training loss per epoch for four model variants" width="49%">
</p>

**Re-checked in 2026:** the selected model's saved checkpoint, run on SLAKE's official English splits:

| Split | Accuracy | Yes/no | Open-ended |
|---|---|---|---|
| Validation (1,053 questions) | 77.1% | 78.9% | 75.9% |
| Test, held out (1,061 questions) | **76.4%** | 76.7% | 76.3% |

This is consistent with the report. The small gap is because the team validated on its own random split.

The team also fine-tuned Florence-2, a generative vision-language model, and evaluated it with BLEU, METEOR and ROUGE-L.

## Grad-CAM findings

Grad-CAM was added so a clinician could check *why* the model gave an answer, not just *what* it answered. It
proved useful in exactly that role:

![Right answer, wrong reason](docs/synpic55245_gradcam.png)

In this example the model answers "Yes" with 95% confidence, but the heatmap shows it looking at the eye sockets rather
than the mass. The answer is right for the wrong reason, which is the kind of shortcut that accuracy numbers hide.
That example comes from the earlier VQA-RAD checkpoint, but the final SLAKE model shows the same pattern:

![Wrong answer, attention off the brain](docs/slake_xmlab436_gradcam.png)

Here it answers "Left" when the abnormality is on the right, and its attention falls below the brain. Even at about 76%
accuracy, the model often isn't looking where a radiologist would.

The same thing showed up during the project. In this pair from the team's final presentation, both heatmaps come with
the same scan, the same question and the same answer ("No"), yet one spreads over the brain and the other sits at the
bottom edge of the skull:

![Two Grad-CAM heatmaps for "Are regions of the brain infarcted?", both answering No, with attention in different places](docs/gradcam_brain_two_heatmaps.png)

Other observed limitations:
- ResNet's final feature map is only 7×7, so heatmaps are coarse. Next steps would be an earlier layer or Grad-CAM++.
- Confidence is often low on open-ended diagnosis questions (for example, 22% for a correct "Lung Cancer").

## Attention and explainability experiments (Roy S Hegde)

[experiments/attention_and_gradcam/](experiments/attention_and_gradcam) holds the original code from the VGG-16 stage
of the project (March–April 2025). It's kept as a record of the work, not wired into the current ResNet-18 model.

| File | What it does |
|---|---|
| [soft_attention_fusion.py](experiments/attention_and_gradcam/soft_attention_fusion.py) | Learned gate (Linear–Tanh–Linear–Sigmoid) that weights the combined image and question features before fusion |
| [cross_modal_attention.py](experiments/attention_and_gradcam/cross_modal_attention.py) | Two-way multi-head attention: question tokens attend to image regions and vice versa |
| [vgg16_spatial_encoder.py](experiments/attention_and_gradcam/vgg16_spatial_encoder.py) | VGG-16 encoder that also returns its 7×7 spatial feature map, so attention and Grad-CAM can be visualized |
| [grad_cam_vgg16.py](experiments/attention_and_gradcam/grad_cam_vgg16.py), [visualize_attention.py](experiments/attention_and_gradcam/visualize_attention.py) | Hook-based Grad-CAM on VGG-16 `features[29]`, and heatmap overlays titled with the question and answer |
| `*.ipynb` | Visual tests and batch Grad-CAM runs |

![Early VGG-16 Grad-CAM](experiments/attention_and_gradcam/heatmaps/gradcam_sample_1.png)

The early heatmaps (above) were diffuse and missed the lesion. The causes were VGG-16's coarse 7×7 final feature map
and a model trained for only one epoch. That diagnosis informed the later ResNet-18 Grad-CAM and the suggestions to
use an earlier layer or Grad-CAM++. On the full SLAKE comparison, soft-attention fusion scored 75.50% against 77.97% for
plain concatenation, so the team kept the simpler design.

### Prototype inference backend
[backend/](backend) is a FastAPI service (`POST /predict` with an image and a question) that serves the ResNet-18 +
PubMedBERT model trained on SLAKE (228 answers). Before running the model, it filters questions with
[llm_guard.py](backend/app/llm_guard.py): a regex blocklist for off-topic or too-short inputs, plus a TF-IDF overlap check
against typical radiology questions.

```bash
cd backend
pip install -r requirements.txt
python -m app.test_llm_guard           # guard test cases, no model needed
uvicorn app.main:app --reload          # needs saved_model/medvqa_epoch_10.pth (see "Model weights")
```

Tested end to end in 2026 with real SLAKE test questions. It correctly returned "No" for "Does the picture contain
liver?" and "Lung Cancer" for "What diseases are included in the picture?", and it rejected "tell me a joke".

The final product used a Gemini-based agent backend instead (built by Dipesh, on the team repo's `app` branch).

## Run the demo on CPU (no GPU needed)

Training needs a GPU, but answering questions with the trained checkpoint runs on an ordinary laptop in a few seconds.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt

python demo.py --image examples/slake_xmlab102.jpg --question "What diseases are included in the picture?"
python demo.py --model vqarad --image examples/synpic55245.jpg --question "Is the mass compressing the mid brain on this section?"
```

Output: the top 3 answers with probabilities, plus a figure (scan | Grad-CAM) saved to `outputs/`. The first run downloads
PubMedBERT and the ResNet-18 ImageNet weights (about 500 MB).

### Model weights
The checkpoints are too large for git, so they're attached to the [v1.0 release](../../releases/tag/v1.0) (SHA-256 checksums are in the release notes):

| Model | File | Put it in | Notes |
|---|---|---|---|
| `slake` (default) | [`medvqa_epoch_10.pth`](../../releases/download/v1.0/medvqa_epoch_10.pth) (489 MB) | `backend/saved_model/` | Final model, SLAKE, 228 answers; also used by the backend |
| `vqarad` | [`medvqa_epoch_20_withoutgc.pth`](../../releases/download/v1.0/medvqa_epoch_20_withoutgc.pth) (489 MB) | `models/` | Earlier model, VQA-RAD; answer labels recovered (see below) |

### Note on the VQA-RAD answer labels
The original `label2ans.json` doesn't match the label order the VQA-RAD checkpoint was trained with. The order was built from
a Python `set`, which changes between runs. [recovered_label2ans.json](recovered_label2ans.json) rebuilds the mapping
for the 24 labels the model actually predicts, by matching each label to the answer it most often co-occurs with on
VQA-RAD:
- Yes/no answers agree with ground truth 79% of the time, across 1,193 questions.
- Open-ended labels with little evidence are flagged as "weakly recovered" in the demo output.

The dataset includes the training split, so treat these figures as indicative.

## Training from scratch (GPU)

`train.py` trains the final model on SLAKE (English questions only, 10 epochs).

1. Download [SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE) into `data/slake/` (unzip `imgs.zip` so you have `data/slake/imgs/`).
2. Copy `train.json` to `train_valid.json` and `validation.json` to `validate_valid.json`. The team trained on cleaned copies with these names; the cleaning script was not kept, so the plain files are the closest substitute.
3. `pip install -r requirement.txt` (the original CUDA environment).
4. `python train.py`

To train on VQA-RAD instead, put it in `data/vqa/` (`question-answer.json` plus an `image/` folder) and switch to the commented-out VQA-RAD block at the bottom of `train.py`.

## Team

| Member | Role |
|---|---|
| Dipesh Shrestha | Team lead. Model architecture, data pipelines, training, evaluation, inference; VLM experiments; backend and AI agent |
| Kaniz Fatema Mithun | Streamlit prototype, documentation, team coordination |
| Sagar Thapa | React/Next.js web app, model evaluation and hyperparameter tuning |
| Roy S Hegde | Visualization lead. Soft-attention and cross-attention fusion experiments, Grad-CAM explainability, prototype FastAPI inference backend with a question guard |

**2026 follow-up (Roy S Hegde):** made the trained models runnable on CPU ([demo.py](demo.py)), re-verified the
final model on SLAKE's held-out test set (76.4%), recovered the VQA-RAD model's lost answer-label mapping, and fixed a colour-channel bug in the Grad-CAM overlay. The bug made high-attention
regions render blue instead of red.

The web app, AI agent (Gemini) and organ segmentation (PSPNet) were part of the wider project and are not in this
repository. The first user interface was a Streamlit prototype:

![Streamlit prototype: upload a chest X-ray, ask "where is the problem?", get the answer "Lungs"](docs/streamlit_prototype.jpg)

## Data and references
- `examples/synpic*.jpg` are from VQA-RAD: Lau et al., *A dataset of clinically generated visual questions
  and answers about radiology images*, Scientific Data, 2018. Images originate from MedPix.
- `examples/slake_*.jpg` are from SLAKE: Liu et al., *SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical VQA*, ISBI 2021.
- Grad-CAM: Selvaraju et al., ICCV 2017.
- The architecture diagram, training curves, brain heatmap pair and Streamlit screenshot in `docs/` come from the
  team's 2025 project presentations.
