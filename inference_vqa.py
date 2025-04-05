## Inference.py
import torch
import torchvision.transforms as transforms
from PIL import Image
from transformers import AutoTokenizer
import json
import os
from train_vq import convert_to_rgb
import numpy as np
import random
# Assuming med_vqa.py is in the same directory or PYTHONPATH
try:
    from model.med_vqa_vq import MedVQA
except ImportError:
    print("Error: Could not import MedVQA. Make sure med_vqa.py is accessible.")
    exit()

SEED = 42
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

np.random.seed(SEED)
random.seed(SEED)

# --- Configuration ---
# Path to the JSON file containing the label-to-answer mapping
LABEL_MAP_PATH = './top100_label2ans.json' # Assumes it's in the same directory
#LABEL_MAP_PATH = './all_label2ans.json'
# Path to the trained model checkpoint (UPDATE THIS CAREFULLY!)
#MODEL_PATH = "./models/medvqa_best_model.pth" #<-- EXAMPLE: Check epoch number and if it's the correct 'best' model file
MODEL_PATH = "./models/medvqa_epoch_7.pth"
# Name of the text tokenizer used during training
TEXT_MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
# Max sequence length used during training (MUST MATCH MedVQADataset)
MAX_SEQ_LEN = 128 # As used in MedVQADataset and train.py examples
PROJ_DIM_INF = 512           # Match train.py PROJ_DIM
FUSION_HIDDEN_DIM_INF = 1024
# --- Setup Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Load Label Mapping and Get num_classes ---
if not os.path.exists(LABEL_MAP_PATH):
    print(f"Error: Label mapping file not found at {LABEL_MAP_PATH}")
    exit()
try:
    with open(LABEL_MAP_PATH, 'r') as f:
        # Load JSON - keys will be strings, which is needed for lookup later
        label2ans_str_keys = json.load(f)
        # Calculate num_classes based on the number of entries in the map
        num_classes = len(label2ans_str_keys)
    if num_classes == 0:
        print("Error: Label mapping file is empty or invalid.")
        exit()
    print(f"Loaded label mapping with {num_classes} classes.")
except Exception as e:
    print(f"Error loading or processing label mapping file {LABEL_MAP_PATH}: {e}")
    exit()

# --- Initialize Model ---
# Instantiate the model with the dynamically determined number of classes
# Pass other hyperparameters if they were non-default during training initialization
print(f"Initializing MedVQA model with num_classes={num_classes}")
try:
    # Ensure you pass any other non-default args used when creating MedVQA in train.py
    # e.g., image_feat_dim, fusion_hidden_dim if they differ from defaults
    model = MedVQA(
        num_classes=num_classes,
        text_model_name=TEXT_MODEL_NAME,
        proj_dim=PROJ_DIM_INF,                 # <-- ADD THIS
        fusion_hidden_dim=FUSION_HIDDEN_DIM_INF # <-- ADD THIS
    )
except Exception as e:
     print(f"Error initializing MedVQA model: {e}")
     print("Ensure num_classes is correct and MedVQA class definition matches training.")
     exit()

# --- Load Trained Weights ---
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model checkpoint file not found at {MODEL_PATH}")
    print("Please ensure the path is correct and the file exists.")
    exit()
try:
    # Load the state dictionary from the checkpoint file
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"Successfully loaded trained model weights from {MODEL_PATH}")
    print("--- Output FC Layer Inspection ---")
    print("Weight shape:", model.output_fc.weight.shape) # Should be [num_classes, fusion_hidden_dim]
    print("Bias shape:", model.output_fc.bias.shape)     # Should be [num_classes]
    print("Sample Weights (Index 7):", model.output_fc.weight[7, :10].tolist()) # Check weights connected to output 7
    print("Bias (Index 7):", model.output_fc.bias[7].item())
    print("Mean Bias:", model.output_fc.bias.mean().item())
    print("Std Dev Bias:", model.output_fc.bias.std().item())
    print("---------------------------------")
except Exception as e:
    print(f"Error loading model state_dict from {MODEL_PATH}: {e}")
    print("Ensure the checkpoint file is valid and compatible with the MedVQA model structure.")
    print("If loading weights saved differently, consider using 'strict=False', but this might indicate issues.")
    # Example: model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    exit()

# Move model to the appropriate device and set to evaluation mode
model.to(device)
model.eval()
print("Model moved to device and set to evaluation mode.")

# --- Image Preprocessing Function (MATCH TRAINING) ---
def preprocess_image(image_path):
    """Preprocesses the image to match the training transforms."""
    # --- USE THE EXACT SAME TRANSFORMS AS IN train.py ---
    IMG_SIZE = 224 # Must match training
    IMG_MEAN = [0.485, 0.456, 0.406] # Must match training
    IMG_STD = [0.229, 0.224, 0.225] # Must match training

    transform = transforms.Compose([
        # Use the named function or lambda if defined globally
        transforms.Lambda(convert_to_rgb),
        transforms.Resize((IMG_SIZE, IMG_SIZE)), # Direct resize, not Resize/CenterCrop
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)
    ])
    # --- End Transform Definition ---
    try:
        # Open image (RGB conversion is now handled by transform)
        image = Image.open(image_path)
        print(f"Image {image_path} loaded successfully.")
        # Apply transforms, add batch dimension, move to device
        return transform(image).unsqueeze(0).to(device)
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return None
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

# --- Text Preprocessing Function (MATCH TRAINING) ---
# Load the tokenizer used during training
try:
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    print(f"Tokenizer '{TEXT_MODEL_NAME}' loaded successfully.")
except Exception as e:
    print(f"Error loading tokenizer '{TEXT_MODEL_NAME}': {e}")
    exit()

def preprocess_question(question):
    """Tokenizes the question using the training tokenizer and settings."""
    inputs = tokenizer(
        question,
        return_tensors="pt",      # Return PyTorch tensors
        padding="max_length",     # Pad to max_length
        truncation=True,          # Truncate if longer than max_length
        max_length=MAX_SEQ_LEN    # Use the same max_length as training
    )
    # Move tensors to the correct device
    return inputs["input_ids"].to(device), inputs["attention_mask"].to(device)

# --- Inference Function ---
# --- Inference Function (with Top-5 printing) ---
def infer(image_path, question):
    """Performs inference using the loaded model and preprocessed inputs."""
    # 1. Preprocess image
    image_tensor = preprocess_image(image_path)
    if image_tensor is None:
        print("Aborting inference due to image processing error.")
        return None # Handle image processing error

    # 2. Preprocess question
    try:
        input_ids, attention_mask = preprocess_question(question)
        print("Question preprocessed successfully.")
    except Exception as e:
        print(f"Error preprocessing question: {e}")
        return None

    # 3. Perform inference
    print("Running model inference...")
    # Make sure model is in eval mode (should be set outside the function, but good practice)
    model.eval()
    with torch.no_grad(): # Disable gradient calculations for inference
        try:
            # Get raw logits from the model
            logits = model(image_tensor, input_ids, attention_mask)

            # --- Calculate Probabilities and Top 5 ---
            # Apply softmax to logits to get probabilities
            probabilities = torch.softmax(logits, dim=1)

            # Get the top 5 probabilities and their corresponding class indices
            top_p, top_class_indices = torch.topk(probabilities, 5, dim=1)

            # Get the index of the single best prediction (Rank 1)
            predicted_class_index = top_class_indices[0, 0].item() # Access first element of the batch and first prediction

            print("\n--- Top 5 Predictions ---")
            # Loop through the top 5 results for printing
            for i in range(top_p.shape[1]): # Iterate through the k=5 dimension
                idx = top_class_indices[0, i].item() # Get the class index for rank i+1
                prob = top_p[0, i].item()           # Get the probability for rank i+1

                # Use the STRING version of the index for lookup in the loaded dict
                # Add error handling for missing keys
                answer_text = label2ans_str_keys.get(str(idx), "--- Unknown Label Index ---")

                print(f"  Rank {i+1}: Index={idx:<5} Prob={prob:.4f}  Answer='{answer_text}'")
            print("-------------------------\n")
            # --- End Top 5 ---

            print("Inference completed.")
            # Return only the index of the single best prediction, as before
            return predicted_class_index

        except Exception as e:
            print(f"Error during model forward pass: {e}")
            import traceback
            traceback.print_exc() # Print detailed traceback for debugging
            return None

# --- Keep the rest of your inference.py script the same ---
# (Including the main execution block that calls this infer function)


# --- Run Inference Example ---
# Define the path to your test image (MAKE SURE THIS FILE EXISTS)
#image_path = "./image.jpg" # Update with your actual test X-ray image path
image_path = "./image.jpg"
# Define the question you want to ask
#question = "Is the lungs infected?"
#question = "What is the diagnosis?"
#question = "Is there any abnormality in the image?"
#question = "Are the lungs normal appearing?"
question = "What is the modality by which the image was taken?"
print(f"\n--- Starting Inference ---")
print(f"  Image Path: {image_path}")
print(f"  Question: '{question}'")

# Get the predicted label index
predicted_label_index = infer(image_path, question)

# Map the predicted index back to the answer text
if predicted_label_index is not None:
    # Use the STRING version of the index for lookup in the loaded dict
    predicted_answer = label2ans_str_keys.get(str(predicted_label_index))

    if predicted_answer is not None:
        print(f"\n--- Inference Result ---")
        print(f"Predicted Label Index: {predicted_label_index}")
        print(f"Predicted Answer Text: {predicted_answer}")
    else:
        # This case should ideally not happen if num_classes was derived correctly
        print(f"\n--- Inference Error ---")
        print(f"Predicted Label Index {predicted_label_index} not found in label mapping!")
else:
    print("\n--- Inference Failed ---")
    print("Check previous error messages for details.")