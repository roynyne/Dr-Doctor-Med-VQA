# # '''
#   using vlm   
# # '''

import os

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoProcessor, Trainer, TrainingArguments
import torch
import evaluate
import numpy as np
from PIL import Image

## Clear any cache in the cuda
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

# log the training offline
os.environ["WANDB_MODE"] = "offline" #

# select the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

# Model 
model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-base-ft", trust_remote_code=True).to(device)

# Freeze the model vision tower
for param in model.vision_tower.parameters():
    param.requires_grad = False

# processor of the model
processor = AutoProcessor.from_pretrained("microsoft/Florence-2-base-ft", trust_remote_code=True)

# Load the dataset from huggingface
ds = load_dataset("BoKelvin/SLAKE")

# Separate train, test and validation dataset
train_dataset = ds["train"]
test_dataset = ds['test']
val_dataset = ds['validation']

# Data path for the image
DATAPATH = os.environ.get("SLAKE_DIR", "./data/slake")  # folder containing Slake1.0 imgs/

# image path
IMAGEPATH = os.path.join(DATAPATH, "imgs")

from torchvision import transforms
transforms  = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            # transforms.Normalize(mean=[0.5], std=[0.5])
        ])

def collate_fn(batch):
  questions = [f"{x['question']}" for x in batch]
  # Image.open(os.path.join(self.image_path, image_name)).convert("RGB") # Changed to "RGB" to keep 3 color channels
  images = [transforms(Image.open(os.path.join(IMAGEPATH, x["img_name"])).convert("RGB")) for x in batch]
  answers = [x["answer"] for x in batch]

  inputs = processor(text=questions, images=images, padding=True, return_tensors="pt") 
  labels = processor.tokenizer(answers, padding=True, return_tensors="pt").input_ids
  labels[labels == processor.tokenizer.pad_token_id] = -100
  inputs["labels"] = labels
  return inputs



# Evaluation metrics
bleu, meteor, rouge = map(evaluate.load, ["bleu", "meteor", "rouge"])

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = processor.tokenizer.batch_decode(np.argmax(preds[0], axis=-1), skip_special_tokens=True)
    labels = processor.tokenizer.batch_decode(np.where(labels != -100, labels, processor.tokenizer.pad_token_id), skip_special_tokens=True)
    preds, labels = [p.strip() for p in preds], [l.strip() for l in labels]

    return {
        "bleu": bleu.compute(predictions=preds, references=[[l] for l in labels])["bleu"],
        "meteor": meteor.compute(predictions=preds, references=labels)["meteor"],
        "rougeL": rouge.compute(predictions=preds, references=labels)["rougeL"],
    }


# Defining the training arguments
training_args = TrainingArguments(
    output_dir="./Florence-2-vqa",
    per_device_train_batch_size=4,  # Reduced batch size
    # per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,  # Accumulate gradients over 4 steps
    num_train_epochs=10,
    # learning_rate=1.8e-6,
    learning_rate=1.8e-6,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    report_to="wandb",
    save_total_limit=3,
    remove_unused_columns=False
)


# Preparing the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset.select(range(750)),
    data_collator=collate_fn,
    compute_metrics=compute_metrics # if you want to evaluate with NLP or other metrics (optional)
)

# Train the model
trainer.train()
