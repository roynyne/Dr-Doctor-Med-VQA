# train.py

# --- (Keep ALL imports at the top) ---
# train.py

# --- (Keep ALL imports at the top) ---
import os
import torch
# ... other imports ...
from collections import Counter
import traceback
import re
import numpy as np # Keep if needed by Counter or other ops
# ... local imports (MedVQADataset, map functions, MedVQA) ...
from data_pipeline.med_vqa_datasets_vq import (
    MedVQADataset, collate_fn,
    map_answer_to_label_original,
    map_answer_to_label_top_n
)
from torch.utils.data import DataLoader
from model.med_vqa_vq import MedVQA
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import json
from transformers import AutoTokenizer
from torchvision import transforms
# --- (Keep Configuration) ---
DATASET_PATH = "./data/vqa"
IMAGE_PATH = os.path.join(DATASET_PATH, "image")
ANNOTATION_FILE = os.path.join(DATASET_PATH, "question-answer.json")
MAPPING_SAVE_DIR = "."
# --- ADD THIS LINE ---
TEXT_MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract" # Define the model name
# --- ---
CHECKPOINT_SAVE_PATH = "models"

# --- (Keep Model Hyperparameters d) ---
PROJ_DIM = 512
FUSION_HIDDEN_DIM = 1024
NUM_EPOCHS = 2
TRAIN_BATCH_SIZE = 16
VAL_BATCH_SIZE = 1
BASE_LR_MAIN = 2e-5   # Renamed LRs for clarity in main scope
BACKBONE_LR_MAIN = 1e-5
WEIGHT_DECAY = 0.01
GRADIENT_CLIP_NORM = 1.0
USE_TOP_N = True
TOP_N_CLASSES = 100
OTHER_TOKEN_NAME = "[Other]"
USE_WEIGHTS = True # Set True/False as desired
TEXT_MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
# --- (Keep normalize_answer function) ---

def normalize_answer(answer):
    """
    Normalizes an answer string: lowercase, strips whitespace,
    removes punctuation, maps synonyms, and standardizes terms.
    """
    if answer is None:
        return None

    # Start with converting to string, lowercasing, and stripping whitespace
    ans_str = str(answer).lower().strip()

    # Remove punctuation (except hyphens within words if needed, but simple removal is often fine)
    # Keep hyphens for things like T2-weighted for now, handle in map
    ans_str = re.sub(r'[^\w\s-]', '', ans_str) # Removes punctuation except word chars, whitespace, hyphen

    # --- Comprehensive Synonym Map based on provided ans2label.json ---
    synonym_map = {
        # --- Yes/No/Uncertainty ---
        "yes": "yes",
        "no": "no",
        "maybe": "uncertain",
        "not sure": "uncertain",
        "not sure.": "uncertain", # Handle potential leftover punctuation if regex fails
        "a bit": "uncertain", # Or map to 'small amount'? Context dependent. Let's use uncertain.

        # --- Modalities & Views ---
        "ct": "ct", "computed tomography": "ct",
        "non-contrast ct": "non-contrast ct",
        "contrast ct with gi and iv contrast": "contrast ct", # Simplify
        "ct with gi and iv contrast": "contrast ct",
        "ct with contrast": "contrast ct",
        "x-ray": "x-ray", "xr": "x-ray", "plain film": "x-ray", "xray": "x-ray",
        "chest x-ray": "x-ray", "chest xray": "x-ray", "cxr": "x-ray",
        "radiograph": "x-ray", "plain film x-ray": "x-ray", "chest radiograph": "x-ray",
        "x-ray plain film": "x-ray", "xray - plain film": "x-ray", "plain film xray": "x-ray",
        "chest x ray": "x-ray",
        "mri": "mri", "magnetic resonance imaging": "mri",
        "mr - flair": "mri flair", "flair": "mri flair", "mri-flair": "mri flair",
        "mr flair": "mri flair", "mri flair": "mri flair", "mri/flair": "mri flair",
        "t2 weighted mri": "mri t2", "t2 weighted": "mri t2", "t2-weighted": "mri t2", "t2": "mri t2",
        "mr - t2 weighted": "mri t2", "mri - t2 weighted": "mri t2", "mri t2 weighted": "mri t2",
        "t2-mri": "mri t2",
        "mri diffusion weighted": "mri dwi", "dwi": "mri dwi", "diffusion weighted imaging (dwi)": "mri dwi",
        "mri-dwi": "mri dwi", "dwi diffusion weighted": "mri dwi",
        "mr - adc map": "mri adc",
        "mri - t1 weighted": "mri t1", # Assuming t1 exists or might
        "ultrasound": "ultrasound",
        "axial": "axial view", "axial plane": "axial view",
        "coronal": "coronal view", "coronal plane?": "coronal view", # Treat question mark same
        "pa": "pa view", "posterior-anterior": "pa view", "posteroanterior": "pa view",
        "pa xray": "pa view", # Assume context means PA view x-ray
        "ap": "ap view",

        # --- Contrast & Enhancement ---
        "contrast": "contrast enhanced",
        "iv contrast": "contrast enhanced",
        "with contrast": "contrast enhanced",
        "gadolinium": "contrast enhanced", # Gad is MRI contrast
        "non-contrast": "non-contrast",
        "non-enhanced": "non-contrast",
        "enhancement": "contrast enhancement", # Noun form
        "aorta enhancement": "contrast enhancement", # Example of enhancement
        "enhancement of vessels": "contrast enhancement",
        "less enhancement": "decreased enhancement",
        "ring enhancing lesion": "ring-enhancing lesion", # Standardize hyphen
        "ring-enhancing": "ring-enhancing",
        "ring-enhancing lesion": "ring-enhancing lesion",
        "ring-enhancing lesions": "ring-enhancing lesion", # Singular
        "ring enhancing lesion in the right frontal lobe": "ring-enhancing lesion", # Extract core finding
        "ring enhancing lesion in the left occipital lobe": "ring-enhancing lesion",

        # --- Laterality ---
        "left": "left",
        "on the left": "left",
        "left side": "left",
        "right": "right",
        "on the right": "right", # Example specific location removed
        "right side": "right",
        "bilateral": "bilateral",
        "both": "bilateral",
        "both sides": "bilateral",

        # --- Anatomy (Singular, Normalized) ---
        "lungs": "lung", "lung": "lung", "bilateral lungs": "lung", # Specify bilateral if needed? No, keep simple.
        "brain": "brain", "the brain": "brain",
        "kidneys": "kidney", "kidney": "kidney", "left kidney": "kidney", "right kidney": "kidney", "the left kidney": "kidney",
        "pancreas": "pancreas", "the pancreas": "pancreas", "pancreatic body": "pancreas", "head of the pancreas": "pancreas", "the pancreatic head": "pancreas",
        "liver": "liver", "the liver": "liver", "left hepatic lobe": "liver", "right lobe of the liver": "liver",
        "heart": "heart", "cardiac region": "heart",
        "appendix": "appendix", "proximal aspect of the appendix": "appendix", "adjacent to the appendix": "appendix", "posterior to the appendix": "appendix",
        "spleen": "spleen",
        "gallbladder": "gallbladder",
        "stomach": "stomach", "gastric antrum": "stomach", "stomach bubble": "stomach",
        "bowel": "bowel", "intestine": "bowel", "intestines": "bowel", "in the bowel": "bowel", "in the bowels": "bowel",
        "large bowel": "large bowel", "ascending colon": "colon", "descending colon": "colon", "right colon": "colon",
        "sigmoid flexture of the colon": "sigmoid colon", "cecum": "cecum", "the base of the cecum": "cecum",
        "jejunum": "small bowel", "small bowel": "small bowel", "the small intestines": "small bowel", "ileum": "small bowel", # Assuming terminal ileum
        "aorta": "aorta", "the aorta": "aorta", "thoracic aorta": "aorta", "width of aorta": "aorta",
        "diaphragm": "diaphragm", "the diaphragm": "diaphragm", "r hemidiaphragm": "diaphragm", "right hemidiaphragm": "diaphragm",
        "ribs": "rib", "3rd rib": "rib", "7th rib": "rib", # Generalize ribs
        "vertebrae": "vertebrae", "l2": "vertebrae", "l2-3": "vertebrae", "t5": "vertebrae", # Generalize spine level
        "psoas muscle": "psoas muscle", "psoas muscles": "psoas muscle", "psoas major muscle": "psoas muscle",
        "basal ganglia": "basal ganglia", "basal ganglia (caudate and putamen)": "basal ganglia",
        "cerebellum": "cerebellum", "right cerebellum": "cerebellum", "left cerebellum": "cerebellum", "bilateral cerebellum": "cerebellum", "right posteroinferior cerebellum": "cerebellum",
        "frontal lobe": "frontal lobe", "r frontal lobe": "frontal lobe", "right frontal lobe": "frontal lobe", "bilateral frontal lobes": "frontal lobe", "the right frontal lobe": "frontal lobe",
        "occipital lobe": "occipital lobe", "left occipital lobe": "occipital lobe", "the left occipital lobe": "occipital lobe",
        "temporal lobe": "temporal lobe", "left temporal lobe": "temporal lobe", "right temporal lobe": "temporal lobe",
        "parietal lobe": "parietal lobe", "left parietal lobe": "parietal lobe", "right parietal": "parietal lobe", "bilateral parietal lobes": "parietal lobe", "right parietal lobe": "parietal lobe",
        "thalamus": "thalamus", "left thalamus": "thalamus",
        "ventricles": "ventricles", "lateral ventricles": "ventricles", "4th ventricle": "ventricles", "the 3rd ventricle and the lateral ventricles": "ventricles", "right lateral ventricle": "ventricles", "left temporal horn": "ventricles", "the posterior horn of the left lateral ventricle": "ventricles",
        "pineal gland": "pineal gland", "pineal region": "pineal gland",
        "pituitary fossa": "suprasellar region", "sella and suprasellar cistern": "suprasellar region", "suprasellar cistern": "suprasellar region", "suprasellar": "suprasellar region",
        "maxillary sinuses": "maxillary sinus",
        "trachea": "trachea", "right side of the trachea": "trachea", "paratracheal area": "paratracheal", # Keep distinct location
        "bronchus": "bronchus", "the right bronchus": "bronchus", "the right mainstem bronchus is more in line with the trachea than the left": "bronchus", # Extract object
        "costophrenic angle": "costophrenic angle", "sharp costophrenic angles": "costophrenic angle", "the left costophrenic angle is blunted": "costophrenic angle blunting", # Add finding
        "mediastinum": "mediastinum", "anterior mediastinum": "mediastinum",
        "hilum": "hilum", "right lung hilum": "hilum", "in the right hilum": "hilum",
        "peritoneum": "peritoneum", "left lateral aspect of anterior peritoneum": "peritoneum",
        "retroperitoneum; retroperitoneal space": "retroperitoneum",
        "skull": "skull",
        "hip bones": "pelvis", # Assume hip bones means pelvis
        "sacroiliac joint": "sacroiliac joint",
        "breasts": "breast",
        "choroid plexus": "choroid plexus",
        "pons": "pons",
        "gray matter": "gray matter",
        "white matter": "white matter",
        "corpus callosum": "corpus callosum", # From 'bilateral frontal lobes and body of corpus callosum'
        "nucleus pulposus": "nucleus pulposus", # Disc material
        "ivc": "ivc", # Inferior Vena Cava
        "portal vein": "portal vein",
        "basilar artery": "basilar artery", "distal basilar artery": "basilar artery",
        "right mca": "mca", "left mca": "mca", # Middle Cerebral Artery
        "right pca": "pca", # Posterior Cerebral Artery
        "right pica": "pica", # Posterior Inferior Cerebellar Artery
        "right subclavian vein": "subclavian vein", "mid left subclavian vein": "subclavian vein",
        "right sylvian fissure": "sylvian fissure",
        "vasculature": "vascular", "blood vessel": "vascular", "in the vasculature": "vascular",
        "rectus abdominus": "rectus abdominus muscle", "left rectus abdominus": "rectus abdominus muscle",
        "medial rectus": "rectus muscle", "medial and lateral rectus": "rectus muscle", # Eye muscles

        # --- Pathologies & Findings ---
        "abnormal": "abnormal",
        "normal": "normal",
        "none": "none", "nothing": "none",
        "abscess": "abscess", "abcess": "abscess",
        "calcification": "calcification", "calcifications": "calcification", "atherosclerotic calcification": "calcification", "calcified atherosclerosis": "calcification",
        "cancer": "cancer", # Keep generic term if used
        "mass": "mass", "left lobe mass 1.5 x 1.8 cm": "mass", # Extract core finding
        "lesion": "lesion", "a bullous lesion": "lesion", "cystic lesions": "cyst", # Be more specific if possible
        "nodule": "nodule", "pulmonary nodules": "nodule", "nodules": "nodule", "nodular opacities": "nodule", "micronodular": "nodule", "single lung nodule": "nodule", "rounded, well-defined pulmonary nodules varying in size and pattern": "nodule",
        "cyst": "cyst", "cystic": "cyst", "exophytic cyst": "cyst", "kidney cyst": "cyst",
        "hemorrhage": "hemorrhage", "bleeding in the right posteroinferior cerebellum": "hemorrhage", "early hemorrhage": "hemorrhage",
        "infarct": "infarct", "infarcts": "infarct", "infarcted areas": "infarct", "cva": "infarct", "acute stroke": "infarct",
        "ischemia": "ischemia", "hypoxic ischemic injury": "ischemia",
        "edema": "edema", "edematous": "edema", "moderate edema": "edema", "pulmonary edema": "pulmonary edema", # Keep specific location if common
        "cerebral edema": "cerebral edema", "there is massive cerebral hemisphere edema": "cerebral edema", "small subdural hematoma with cerebral edema": "subdural hematoma", # Prioritize SDH
        "effusion": "effusion", "pleural effusion": "pleural effusion", "bilateral pleural effusion": "pleural effusion", "right sided pleural effusion": "pleural effusion", "fluid in the pleural space": "pleural effusion",
        "pneumothorax": "pneumothorax", "left apical pneumothorax": "pneumothorax", "hydropneumothorax": "pneumothorax", # Hydro implies fluid + air, but keep simple ptx
        "diverticulitis": "diverticulitis",
        "diverticuli": "diverticulosis", # Presence of diverticula
        "sinusitis": "sinusitis", "chronic sinusitis vs. hemorrhage": "sinusitis", # Prioritize sinusitis
        "appendicitis": "appendicitis",
        "cirrhosis": "cirrhosis", "shrunken and nodular": "cirrhosis", # Description consistent with cirrhosis
        "gallstones": "gallstones",
        "hydrocephalus": "hydrocephalus", "lateral and third ventricular hydrocephalus": "hydrocephalus",
        "scoliosis": "scoliosis",
        "emphysema": "emphysema", "hyperinflation": "emphysema", # Often used interchangeably in descriptions
        "atherosclerosis": "atherosclerosis", # Keep the term if present
        "multiple sclerosis": "multiple sclerosis", "ms plaques": "multiple sclerosis", "white matter plaques": "multiple sclerosis",
        "pneumonia": "pneumonia",
        "hematoma": "hematoma", "epidural hematoma": "epidural hematoma", "subdural hematoma": "subdural hematoma", "right subdural hematoma": "subdural hematoma",
        "fat stranding": "fat stranding", "periappendiceal fluid and fat stranding": "fat stranding",
        "thickening": "thickening", "thickening of bronchi": "airway thickening", # Specific type
        "bronchiectasis": "bronchiectasis",
        "adenopathy": "adenopathy", "lymphadenopathy": "adenopathy",
        "opacity": "opacity", "increased opacity in the left retrocardiac region": "opacity",
        "air": "air",
        "free air": "free air", # Distinct from contained air
        "fluid": "fluid", "csf": "csf", "csf is brightly lit": "csf", "csf is white": "csf", "csf is white.": "csf", "pericholecystic fluid": "fluid", # General fluid finding
        "air fluid level": "air-fluid level",
        "necrosis": "necrosis", "necrotic tissue": "necrosis",
        "ascites": "ascites",
        "volume loss": "volume loss",
        "blunting": "blunting", "costophrenic angle blunting": "costophrenic angle blunting",
        "effacement": "effacement", "sulcal effacement": "sulcal effacement", "reduced sulci": "sulcal effacement", # Similar concept
        "stricture": "stricture", # Implied by irregular contour? Maybe add. "short section irregular contour": "stricture"? Or keep irregular.
        "occlusion": "occlusion", "portal vein occlusion": "occlusion", "basilar artery thrombosis": "occlusion", # Thrombosis leads to occlusion
        "embolus": "embolus",
        "perforation": "perforation", # Implied by extraluminal air? "extraluminal air and small fluid collection": "perforation"? Or keep descriptive.
        "varicocele": "varicocele",
        "nephroblastomatosis": "nephroblastomatosis",
        "omental caking": "omental caking",
        "pleural plaques": "pleural plaques",
        "pres": "pres", # Posterior reversible encephalopathy syndrome
        "blind loop syndrome": "blind loop syndrome",
        "horsehoe kidney": "horseshoe kidney", # Typo correction
        "cavum vergae": "cavum vergae", # Anatomical variant
        "double arch": "double aortic arch", # Common vascular ring
        "soft tissue mass in the region of the terminal ileum with mesenteric lymphadenopathy": "mass", # Simplify

        # --- Descriptive Terms ---
        "hyperintense": "hyperintense", "central hyperintensity and surrounding hypointensity": "hyperintense", # Extract dominant signal
        "hypointense": "hypointense",
        "isointense": "isointense",
        "hypodense": "hypodense", "less dense": "hypodense", "5.6cm focal, predominantly hypodense": "hypodense",
        "hyperdense": "hyperdense", "more dense": "hyperdense",
        "radiolucent": "radiolucent", # X-ray low density
        "radiopaque": "radiopaque", # X-ray high density (Not explicitly present, but good opposite)
        "mixed intensity": "mixed intensity",
        "heterogeneous": "heterogeneous",
        "diffuse": "diffuse",
        "enlarged": "enlarged", "enlarged, fluid-filled": "enlarged", # Simplify description
        "smooth": "smooth",
        "irregular": "irregular", "short section irregular contour": "irregular",
        "loculated": "loculated",
        "well-circumscribed": "well-circumscribed",
        "multilobulated": "multilobulated",
        "solid": "solid",
        "cystic": "cystic", # As description
        "black": "black signal/density", # Clarify it relates to imaging appearance
        "white": "white signal/density",
        "fat": "fat", "adipose tissue": "fat", "fat accumulations": "fat",
        "fatty infiltration": "fatty infiltration",
        "asymmetric": "asymmetric",
        "concentric": "concentric", # Not present, but potential descriptor
        "eccentric": "eccentric", # Not present
        "biconvex": "biconvex",
        "concave": "concave",
        "crescent": "crescentic", # Adjective form
        "lentiform": "lentiform",
        "punctate": "punctate",
        "infiltrative": "infiltrative",
        "exophytic": "exophytic",
        "retrocardiac": "retrocardiac",
        "parasitic": "parasitic", # Finding etiology

        # --- Procedures / Devices / Misc ---
        "biopsy": "biopsy",
        "sternal wires": "surgical hardware", "sternotomy wires and surgical clips": "surgical hardware",
        "mediport": "medical device", "pacemaker": "medical device", "a catheter": "medical device",
        "prior surgery": "prior surgery",
        "artifact": "artifact", "imaging artifacts": "artifact", "motion": "artifact",
        "female": "female",
        "man": "male",
        "supine": "supine position", "lying supine with their feet towards the screen": "supine position",
        "semi-upright position": "semi-upright position",
        "gi": "gi contrast", # Gastrointestinal contrast
        "oral and iv": "oral and iv contrast",
        "haustra": "haustra", # Normal large bowel folds
        "plicae circulares": "plicae circulares", # Normal small bowel folds
        "superficial to the patients skin": "superficial", # Location
        "exterior": "exterior", "outside": "exterior",
        "superior": "superior", "above": "superior",
        "inferior": "inferior", # Add opposite
        "anterior": "anterior",
        "posterior": "posterior", "posteriorly": "posterior",
        "midline": "midline", "in the midline": "midline",
        "central": "central",
        "peripheral": "peripheral", # Add opposite
        "apical": "apical",
        "basal": "basal", "base": "basal",
        "cortical": "cortical",
        "subcortical": "subcortical",
        "juxtacortical": "juxtacortical", # Relevant for MS
        "periventricular": "periventricular", # Relevant for MS
        "subarachnoid": "subarachnoid",
        "extra-axial": "extra-axial",
        "intra-axial": "intra-axial", # Add opposite
        "supratentorial": "supratentorial",
        "infratentorial": "infratentorial", # Add opposite
        "paratracheal": "paratracheal",
        "paravertebral": "paravertebral", # Implied by 'Adjacent to vertebrae'
        "adjacent to vertebrae": "paravertebral",
        "retrocardiac": "retrocardiac",
        "head/neck ct": "head/neck ct", # Study type
        "abdomen and pelvis": "abdomen and pelvis study",
        "abdomen": "abdomen", "the abdomen": "abdomen", "mid abdomen": "abdomen",
        "chest": "chest",
        "cardiopulmonary": "cardiopulmonary",
        "cardiovascular": "cardiovascular",
        "respiratory system": "respiratory",
        "gastrointestinal": "gastrointestinal",
        "cns": "cns", # Central Nervous System
        "musculoskeletal": "musculoskeletal",
        "splenule": "splenule", # Accessory spleen

        # --- Measurements (Keep specific values, normalize format slightly) ---
        # Convert integer numbers to string if they appear as keys
        "12": "12", "2": "2", "4": "4", "1": "1", # Map 'one', 'just one' if needed
        "one": "1", "just one": "1",
        "5 cm": "5 cm", "5cm": "5 cm", "3.4 cm": "3.4 cm",
        "5mm": "5 mm",
        "2.5cm x 1.7cm x 1.6cm": "2.5 x 1.7 x 1.6 cm", # Standardize spacing
        "6.5 x 6.2 x 8.8cm": "6.5 x 6.2 x 8.8 cm",
        "10-20 minutes": "10-20 minutes",
        "~15 minutes\tpotentially faster with newer imaging systems": "~15 minutes", # Simplify
        "5%": "5 percent", # Write out percent

        # --- Questionable/Ambiguous/Needs Context (Map to 'unclear' or keep?) ---
        "air?": "air", # Treat as statement for now
        "location of the contrast?": "unclear finding",
        "trace the gallbladder emptying?": "unclear process",
        "congenital developmental disorder? history of surgery and past manipulation?": "unclear etiology",
        "ruq pain, jaundice,weight loss?": "unclear symptoms", # Right Upper Quadrant
        "stones, cancer, infection, anatomic variants": "differential diagnosis", # List of possibilities
        "toxoplasma, lymphoma, abscesses, other brain tumors": "differential diagnosis",
        "metastases, infection/abcess, glioblastoma": "differential diagnosis",
        "more acute means more inflammation-leading to enhancement?": "unclear mechanism",
        "motor weakness, sensory deficits, and left neglect": "neurologic deficit",
        "quadrantopia, aphasia, memory deficit, etc.": "neurologic deficit",
        "cartilage is not well viewed by x rays": "imaging limitation",
        "if the heart diameter is greater than half the diameter of the thoracic cavity.": "cardiomegaly criteria",
        "it is less than half the width of the thorax": "normal heart size",
        "less than half the thorax": "normal heart size",
        "imagine the patient is laying down and you are looking from the feet": "viewing perspective",
        "lung markings present all the way laterally to the ribs": "normal lung expansion", # Implies no pneumothorax
        "white versus grey matter brightness": "tissue contrast",
        "the right mainstem bronchus is more in line with the trachea than the left": "anatomical description", # Normal anatomy leading to aspiration risk
        "blind-ending loop of bowel arising from the cecum": "appendix description", # Definition of appendix
        "medical process": "unclear term",
        "respiratory \tcardia c\tmusculoskeletal": "unclear term", # Looks like parsing error
        "skull \tcartilage and medulla": "unclear term",
        "heart \tlungs": "unclear term",
        "lungs \tbony thoracic cavit y\tmediastinum and great vessels": "anatomic regions", # List of areas

    }
    # --- End synonym mappings ---

    # Apply map if found, otherwise use original cleaned string
    ans_str = synonym_map.get(ans_str, ans_str)

    # Final whitespace cleanup
    ans_str = ' '.join(ans_str.split())

    # Handle potential empty strings after cleaning
    if not ans_str:
        return None

    return ans_str


# --- Helper function for image transform ---
def convert_to_rgb(img):
    """Converts a PIL Image to RGB."""
    # Add a check just in case something other than a PIL Image is passed
    if hasattr(img, 'convert'):
        return img.convert('RGB')
    return img # Return as is if it doesn't have a convert method

# --- (Keep initialize_model function) ---
def initialize_model(num_classes, proj_dim=PROJ_DIM, text_model_name=TEXT_MODEL_NAME, fusion_hidden_dim=FUSION_HIDDEN_DIM):
    # ... function definition ...ep
    print(f"Initializing MedVQA model with {num_classes} classes and proj_dim={proj_dim}.")
    model = MedVQA(num_classes=num_classes, proj_dim=proj_dim, text_model_name=text_model_name, fusion_hidden_dim=fusion_hidden_dim)
    return model

# --- (Keep setup_optimizer function - using AdamW, ReduceLROnPlateau) ---
def setup_optimizer(model, base_lr=1e-5, backbone_lr=1e-6, weight_decay=0.01, class_weights=None):
    
    """ Sets up AdamW optimizer with differential LRs and criterion. """
    print(f"--- Setting up Optimizer (AdamW) ---")
    print(f"Base LR: {base_lr:.2e}, Backbone LR: {backbone_lr:.2e}, Weight Decay: {weight_decay}")

    # --- Define Loss Criterion ---
    LABEL_SMOOTHING_EPSILON = 0.1 # Hyperparameter: typically 0.1 or 0.05
    print(f"Using Label Smoothing with epsilon = {LABEL_SMOOTHING_EPSILON}")
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=-1,
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING_EPSILON # <-- ADD THIS PARAMETER
    )
    print(f"Criterion: CrossEntropyLoss (ignore_index=-1, weighted={class_weights is not None})")

    # --- Freeze/Unfreeze Parameters ---
    print("Freezing all backbone parameters initially...")
    # Freeze ResNet (Image Backbone)
    num_resnet_params_frozen = 0
    for param in model.resnet.parameters():
        param.requires_grad = False
        num_resnet_params_frozen += param.numel()
    # Freeze Text Backbone
    num_text_params_frozen = 0
    for param in model.text_model.parameters():
        param.requires_grad = False
        num_text_params_frozen += param.numel()
    print(f"Froze {num_resnet_params_frozen} ResNet params, {num_text_params_frozen} Text Model params.")

    # Unfreeze selected layers
    layers_unfrozen_resnet = []
    num_resnet_params_unfrozen = 0
    try:
        for param in model.resnet.layer4.parameters():
            param.requires_grad = True
            num_resnet_params_unfrozen += param.numel()
        layers_unfrozen_resnet.append("layer4")
        print(f"Unfreezing ResNet layers: {layers_unfrozen_resnet} ({num_resnet_params_unfrozen} params)")
    except AttributeError:
        print("Warning: model.resnet.layer4 not found for unfreezing.")

    layers_unfrozen_bert = []
    num_text_params_unfrozen = 0
    try:
        num_bert_encoder_layers = len(model.text_model.encoder.layer)
        bert_layers_to_unfreeze = 2
        if bert_layers_to_unfreeze > 0:
            start_layer = max(0, num_bert_encoder_layers - bert_layers_to_unfreeze)
            for i in range(start_layer, num_bert_encoder_layers):
                for param in model.text_model.encoder.layer[i].parameters():
                    param.requires_grad = True
                    num_text_params_unfrozen += param.numel()
                layers_unfrozen_bert.append(f"encoder.layer.{i}")
    except AttributeError:
         print("Warning: Could not access text_model.encoder.layer for unfreezing.")

    try:
        for param in model.text_model.pooler.parameters():
            param.requires_grad = True
            num_text_params_unfrozen += param.numel()
        layers_unfrozen_bert.append("pooler")
    except AttributeError:
        print("Warning: Text model does not have a 'pooler' attribute.")
    print(f"Unfreezing BERT layers: {layers_unfrozen_bert} ({num_text_params_unfrozen} params)")
    # --- End Freeze/Unfreeze ---


    # --- !!! ADD THIS BLOCK BACK IN !!! ---
    # --- Create Parameter Groups for Differential LR ---
    backbone_params = []
    new_params = []
    print("Grouping parameters for differential learning rates...")
    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad: # Only consider parameters that are not frozen
            trainable_params += param.numel()
            if name.startswith('resnet.') or name.startswith('text_model.'):
                backbone_params.append(param)
            else:
                # Assumes these are image_proj, text_proj, fusion_fc, output_fc
                new_params.append(param)
    print(f"Total model parameters: {total_params}")
    print(f"Trainable model parameters: {trainable_params}")
    print(f" - Backbone params (fine-tune): {sum(p.numel() for p in backbone_params)}")
    print(f" - New layer params: {sum(p.numel() for p in new_params)}")
    # --- End Parameter Grouping ---


    # --- Initialize Optimizer (AdamW recommended) ---
    # Check if parameter lists were populated correctly
    if not new_params and not backbone_params:
         raise ValueError("No trainable parameters found. Check model freezing/unfreezing logic.")
    elif not new_params:
         print("Warning: No parameters found for the 'new_params' group. Using only backbone LR.")
         param_groups_for_opt = [{'params': backbone_params, 'lr': backbone_lr}]
    elif not backbone_params:
         print("Warning: No parameters found for the 'backbone_params' group. Using only base LR.")
         param_groups_for_opt = [{'params': new_params, 'lr': base_lr}]
    else:
         param_groups_for_opt = [
             {'params': new_params, 'lr': base_lr},
             {'params': backbone_params, 'lr': backbone_lr}
         ]

    optimizer = AdamW(param_groups_for_opt, weight_decay=weight_decay)
    print(f"Optimizer: AdamW created with {len(param_groups_for_opt)} param group(s).")

    # --- Initialize ReduceLROnPlateau Scheduler ---
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=2, verbose=True, threshold=0.001)
    print(f"Scheduler: ReduceLROnPlateau initialized.")

    return criterion, optimizer, scheduler
# --- End setup_optimizer ---


def evaluate_model(model, val_loader, criterion, device):
    model.eval() # Set model to evaluation mode
    val_loss = 0.0
    val_correct_preds = 0
    val_total_valid_preds = 0
    nan_or_error_occurred = False

    progress_bar = tqdm(val_loader, desc="Evaluating", leave=False)
    with torch.no_grad(): # Disable gradient calculations
        for batch_idx, batch in enumerate(progress_bar):
            if batch is None or not batch['image'].size(0):
                # print(f"Skipping invalid validation batch {batch_idx}") # Optional
                continue

            try:
                images = batch['image'].to(device)
                input_ids = batch['question_ids'].to(device)
                attention_mask = batch['question_mask'].to(device)
                labels = batch['answer_label'].to(device)

                valid_indices = labels != -1
                valid_labels = labels[valid_indices]

                if valid_labels.numel() == 0:
                    continue

                # Forward pass
                outputs = model(images, input_ids, attention_mask)

                # Check output validity before loss calculation
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    # print(f"!!!--- NaN/Inf detected in model outputs during validation (Batch {batch_idx}) ---!!!") # Optional Debug
                    nan_or_error_occurred = True
                    current_loss = float('nan')
                else:
                    # Calculate loss only for valid outputs & labels
                    loss = criterion(outputs[valid_indices], valid_labels)
                    if torch.isnan(loss):
                        # print(f"!!!--- Validation Loss became NaN (Batch {batch_idx}) ---!!!") # Optional Debug
                        nan_or_error_occurred = True
                        current_loss = float('nan')
                    else:
                        # Accumulate valid loss and calculate accuracy
                        current_loss = loss.item()
                        val_loss += current_loss * valid_labels.size(0)
                        _, predicted = torch.max(outputs[valid_indices], 1)
                        val_correct_preds += (predicted == valid_labels).sum().item()
                        val_total_valid_preds += valid_labels.size(0)

                progress_bar.set_postfix(loss=current_loss)

            except Exception as e:
                 print(f"\n!!! Error during evaluation batch {batch_idx}: {e} !!!")
                 traceback.print_exc()
                 nan_or_error_occurred = True
                 break # Stop validation epoch on error

    progress_bar.close()

    # Calculate final metrics
    if val_total_valid_preds > 0 and not nan_or_error_occurred:
        avg_val_loss = val_loss / val_total_valid_preds
        val_accuracy = (val_correct_preds / val_total_valid_preds) * 100
    else:
        # Return NaN/0 if validation failed or had no valid samples
        avg_val_loss = float('nan')
        val_accuracy = 0.0

    # Return calculated metrics (val_accuracy needed for best model check)
    return avg_val_loss, val_accuracy

# --- Function for training one epoch ---
def train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=None, clip_norm=GRADIENT_CLIP_NORM):
    model.train()
    running_loss = 0.0
    correct_preds = 0
    total_valid_preds = 0

    progress_bar = tqdm(train_loader, desc="Training", leave=False)
    for batch_idx, batch in enumerate(progress_bar):
        if batch is None or not batch['image'].size(0):
            # print(f"Skipping invalid training batch {batch_idx}") # Optional
            continue

        # Move data to device
        images = batch['image'].to(device)
        input_ids = batch['question_ids'].to(device)
        attention_mask = batch['question_mask'].to(device)
        labels = batch['answer_label'].to(device)

        # Filter ignored labels
        valid_indices = labels != -1
        valid_labels = labels[valid_indices]
        if valid_labels.numel() == 0:
            continue

        optimizer.zero_grad()

        try:
            # Forward pass
            if scaler: # AMP path (currently off)
                with torch.cuda.amp.autocast():
                    outputs = model(images, input_ids, attention_mask)
                    loss = criterion(outputs[valid_indices], valid_labels)
            else: # FP32 path
                 outputs = model(images, input_ids, attention_mask)
                 loss = criterion(outputs[valid_indices], valid_labels)

            # Backward pass & Optimize
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
                optimizer.step()

            # Update metrics if loss is valid
            current_loss = loss.item()
            if not (torch.isnan(loss) or torch.isinf(loss)):
                 running_loss += current_loss * valid_labels.size(0)
                 _, predicted = torch.max(outputs[valid_indices], 1)
                 correct_preds += (predicted == valid_labels).sum().item()
                 total_valid_preds += valid_labels.size(0)
                 progress_bar.set_postfix(loss=current_loss)
            else:
                 print(f"\nWarning: NaN/Inf loss in training batch {batch_idx}.")
                 # Consider breaking if NaNs reappear in training
                 # break

        except Exception as e:
            print(f"\n!!! Error during training batch {batch_idx}: {e} !!!")
            traceback.print_exc()
            break # Stop epoch on error

    progress_bar.close()

    # Calculate epoch results
    avg_loss = running_loss / total_valid_preds if total_valid_preds > 0 else float('nan')
    accuracy = (correct_preds / total_valid_preds) * 100 if total_valid_preds > 0 else 0.0
    return avg_loss, accuracy
# --- End train_one_epoch ---


def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device):
    best_val_accuracy = -1.0
    use_amp = False
    scaler = None
    if not use_amp: print("AMP disabled. Running in FP32.")

    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")

        # --- Train ---
        avg_loss, accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, clip_norm=GRADIENT_CLIP_NORM)
        if torch.isnan(torch.tensor(avg_loss)):
            print(f"!!! Training failed in Epoch {epoch+1} due to NaN loss. Stopping. !!!")
            break # Stop training if train loss is NaN
        print(f"Epoch {epoch+1} Training - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")

        # --- Validate ---
        # Initialize validation metrics to default values BEFORE the call
        avg_val_loss = float('nan')
        val_accuracy = 0.0
        validation_successful = False # Flag to track success
        try:
            # Call evaluate_model
            avg_val_loss, val_accuracy = evaluate_model(model, val_loader, criterion, device)
            # Check return values for NaN (evaluate_model should return NaN if errors occurred)
            if not torch.isnan(torch.tensor(avg_val_loss)):
                 validation_successful = True
            else:
                 print(f"!!! Warning: NaN detected during validation return values in Epoch {epoch+1}. !!!")

        except Exception as e:
            # Catch any unexpected error during the evaluate_model call itself
            print(f"!!! Error occurred during evaluate_model call in Epoch {epoch+1}: {e} !!!")
            traceback.print_exc()
            # avg_val_loss remains NaN, validation_successful remains False

        # Print validation results (even if NaN)
        print(f"Epoch {epoch+1} Validation - Loss: {avg_val_loss:.4f}, Accuracy: {val_accuracy:.2f}%")


        # --- Step the learning rate scheduler ---
        # Only step if validation was successful (produced a valid loss)
        if validation_successful:
            scheduler.step(avg_val_loss) # Pass validation loss
        else:
            print("Skipping scheduler step due to failed or NaN validation.")

        # Print LR
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1} - Current Base LR: {current_lr:.2e}")


        # --- Save checkpoints ---
        is_epoch_best = False
        # Only update best if validation was successful AND accuracy improved
        if validation_successful and val_accuracy > best_val_accuracy:
             best_val_accuracy = val_accuracy
             is_epoch_best = True
             print(f"*** New best validation accuracy: {best_val_accuracy:.2f}%. ***")

        if is_epoch_best:
             save_model_checkpoint(model, epoch, save_path=CHECKPOINT_SAVE_PATH, is_best=True)
       

    print("\nTraining finished!")
# --- End train_and_evaluate ---
# ========================================
# --- Checkpoint Saving Function ---
# ========================================
def save_model_checkpoint(model, epoch, save_path="models", is_best=False):
    """
    Saves the model state dictionary to a checkpoint file.

    Args:
        model: The PyTorch model to save.
        epoch: The current epoch number (0-based).
        save_path: The directory to save checkpoints in.
        is_best: Boolean flag indicating if this is the best model so far.
    """
    if not os.path.exists(save_path):
        try:
            os.makedirs(save_path)
            print(f"Created checkpoint directory: {save_path}")
        except OSError as e:
            print(f"Error creating checkpoint directory {save_path}: {e}")
            return # Exit if directory creation fails

    # Always save the checkpoint for the current epoch
    epoch_checkpoint_filename = f"medvqa_epoch_{epoch+1}.pth"
    epoch_checkpoint_path = os.path.join(save_path, epoch_checkpoint_filename)
    try:
        torch.save(model.state_dict(), epoch_checkpoint_path)
        print(f"Saved epoch checkpoint: {epoch_checkpoint_path}")
    except Exception as e:
        print(f"Error saving epoch checkpoint {epoch_checkpoint_path}: {e}")

    # If this is the best model, also save it with a fixed name
    if is_best:
        best_checkpoint_filename = "medvqa_best_model.pth"
        best_checkpoint_path = os.path.join(save_path, best_checkpoint_filename)
        try:
            torch.save(model.state_dict(), best_checkpoint_path)
            print(f"Saved *** BEST *** checkpoint: {best_checkpoint_path}")
        except Exception as e:
            print(f"Error saving best checkpoint {best_checkpoint_path}: {e}")

# --- End save_model_checkpoint ---

# ========================================
# --- CORRECTED Main function ---
# ========================================
def main():
    # --- Setup Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == 'cuda': print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")

    # --- Load Annotations ---
    if not os.path.exists(ANNOTATION_FILE): exit(f"Error: Annotation file not found: {ANNOTATION_FILE}")
    try:
        with open(ANNOTATION_FILE, "r", encoding='utf-8') as file: original_annotations = json.load(file)
        print(f"Loaded {len(original_annotations)} original annotations.")
    except Exception as e: exit(f"Error loading annotations: {e}")

    # --- Normalize Answers ---
    print("Normalizing answers...")
    annotations = [] # Use this list going forward
    for sample in original_annotations:
        normalized_ans = normalize_answer(sample.get("answer"))
        new_sample = sample.copy()
        new_sample['answer'] = normalized_ans
        annotations.append(new_sample)
    print("Answer normalization complete.")

    # --- Analyze Normalized Answer Distribution ---
    print("\n--- Analyzing NORMALIZED Answer Distribution ---")
    # ... (Keep analysis code - it doesn't define valid_labels globally) ...
    answer_counts = Counter(s['answer'] for s in annotations if s.get('answer') is not None)
    samples_with_answer = sum(answer_counts.values())
    num_unique_answers = len(answer_counts)
    print(f"Total Samples: {len(annotations)}")
    print(f"Samples with Normalized Answer: {samples_with_answer}")
    print(f"Number of Unique NORMALIZED Answers Found: {num_unique_answers}")
    if num_unique_answers > 0:
         print("\nTop 20 Most Frequent NORMALIZED Answers:")
         # ... (print distribution) ...
    print("-" * 30)
    # --- End Analysis ---

    # --- Create Answer Mappings ---
    print("\n--- Creating Mappings ---")
    top_answers_set = None
    force_rebuild_maps = True # Rebuild to ensure consistency with USE_TOP_N flag

    try:
        if USE_TOP_N: # USE_TOP_N is defined in hyperparameters section
            print(f"Using Top-{TOP_N_CLASSES} + Other mapping...")
            ans2label, label2ans, top_answers_set = map_answer_to_label_top_n(
                annotations, save_dir=MAPPING_SAVE_DIR, force_rebuild=force_rebuild_maps,
                top_n=TOP_N_CLASSES, other_token=OTHER_TOKEN_NAME
            )
        else:
            print("Using mapping for ALL NORMALIZED answers.")
            ans2label, label2ans = map_answer_to_label_original(
                 annotations, save_dir=MAPPING_SAVE_DIR, force_rebuild=force_rebuild_maps
            )
            # top_answers_set remains None

        num_classes = len(ans2label)
        if num_classes == 0: exit("Error creating mappings: No classes found.")
        print(f"Number of classes for model: {num_classes}")

    except NameError as e: exit(f"Error: Mapping function not defined/imported: {e}")
    except Exception as e: exit(f"Error creating mappings: {e}\n{traceback.format_exc()}")

    # --- Initialize Tokenizer, Transforms ---
    print("\n--- Initializing Tokenizer and Image Transforms ---")
    try:
        text_tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
        print(f"Loaded tokenizer: {TEXT_MODEL_NAME}")
    except Exception as e:
        exit(f"Error initializing tokenizer '{TEXT_MODEL_NAME}': {e}")

    IMG_SIZE = 224 # Standard for many ResNet models, adjust if needed
    IMG_MEAN = [0.485, 0.456, 0.406] # ImageNet mean
    IMG_STD = [0.229, 0.224, 0.225] # ImageNet std

    image_transform = transforms.Compose([
    # --- USE THE NAMED FUNCTION INSTEAD OF LAMBDA ---
    transforms.Lambda(convert_to_rgb),
    # --- Keep the rest ---
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)
    ])
    print(f"Initialized image transforms: ConvertRGB, Resize({IMG_SIZE}x{IMG_SIZE}), ToTensor, Normalize(ImageNet stats)") 
    # --- Create Datasets ---
    # Create full_dataset needed for weight calc OR splitting
    try:
        print("Creating full dataset instance...")
        full_dataset = MedVQADataset(
            annotations, IMAGE_PATH, text_tokenizer, ans2label,
            transform=image_transform, max_seq_len=128,
            top_n_answers_set=top_answers_set,
            other_token=OTHER_TOKEN_NAME if USE_TOP_N else None
        )
        if len(full_dataset) == 0: exit("Error: Full dataset empty.")
    except Exception as e: exit(f"Error creating full_dataset: {e}")

    # --- Calculate Class Weights (Optional Block) ---
    weights_tensor = None # Initialize weights tensor to None

    if USE_WEIGHTS: # USE_WEIGHTS is defined in hyperparameters section
        print("Calculating class weights...")
        all_labels = []
        # Use DataLoader for efficiency
        temp_loader_for_weights = DataLoader(full_dataset, batch_size=128, shuffle=False, num_workers=0)
        for batch in tqdm(temp_loader_for_weights, desc="Collecting labels for weights"):
            if batch is not None and 'answer_label' in batch:
                all_labels.extend(batch['answer_label'].tolist())

        # Define valid_labels INSIDE this block
        valid_labels = [l for l in all_labels if l != -1]
        print(f"Collected {len(all_labels)} total labels, {len(valid_labels)} valid for weight calc.")

        if not valid_labels: # Check INSIDE
            print("Warning: No valid labels for weight calculation. Weights disabled.")
            # weights_tensor remains None
        else:
            # --- Actual weight calculation logic ---
            total_valid_samples = len(valid_labels)
            label_counts = Counter(valid_labels)
            class_weights_calc = torch.ones(num_classes, device=device) # Temp tensor
            print(f"Applying Log Smoothing...")
            for i in range(num_classes):
                if i in label_counts and label_counts[i] > 0:
                    value_to_log = 1.0 + total_valid_samples / float(label_counts[i])
                    class_weights_calc[i] = torch.log(torch.tensor(value_to_log, device=device))
                else: class_weights_calc[i] = 1.0 # Default for unseen/invalid

            max_weight = 50.0
            print(f"Clipping weights to max value: {max_weight}")
            class_weights_calc.clamp_(max=max_weight)
            print(f"Calculated weights stats: min={class_weights_calc.min():.2f}, max={class_weights_calc.max():.2f}, mean={class_weights_calc.mean():.2f})")
            if torch.isnan(class_weights_calc).any() or torch.isinf(class_weights_calc).any():
                print("Error: NaN/Inf in weights. Disabling weights.")
                # weights_tensor remains None
            else:
                weights_tensor = class_weights_calc # Assign final tensor
            # --- End weight calculation ---
    # --- End Weight Calculation Block ---

    # This message only depends on the USE_WEIGHTS flag at the start
    if not USE_WEIGHTS or weights_tensor is None:
        print("Class weights disabled for this run.")
    else:
        print("Class weights enabled.")

    
    try:
        if len(full_dataset) < 2: exit("Error: Dataset too small to split.")
        train_size = int(0.8 * len(full_dataset))
        if train_size == len(full_dataset) and train_size > 0 : train_size -= 1
        val_size = len(full_dataset) - train_size
        print(f"Splitting dataset: Train={train_size}, Validation={val_size}")
        if train_size <= 0 or val_size <= 0: exit("Error: Train/validation split size zero.")
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size], generator=generator)
        print("Dataset splitting complete.")
    except Exception as e: exit(f"Error splitting dataset: {e}")

    # --- Create DataLoaders ---
    print(f"Creating DataLoaders: Train Batch={TRAIN_BATCH_SIZE}, Val Batch={VAL_BATCH_SIZE}")
    num_workers = min(4, os.cpu_count() // 2 if os.cpu_count() else 0)
    pin_memory = device.type == 'cuda'
    try:
        train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=VAL_BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory)
        print(f"Using {num_workers} workers for DataLoaders.")
        if len(train_loader) == 0 or len(val_loader) == 0: print("Warning: Train or Validation DataLoader is empty.")
    except Exception as e: exit(f"Error creating DataLoaders: {e}\n{traceback.format_exc()}")


    # --- Initialize Model, Optimizer, Scheduler ---
    try:
        model = initialize_model(num_classes=num_classes, proj_dim=PROJ_DIM)
        model.to(device)

        # Pass weights_tensor (which is None if USE_WEIGHTS is False)
        criterion, optimizer, scheduler = setup_optimizer(
            model,
            base_lr=BASE_LR_MAIN,
            backbone_lr=BACKBONE_LR_MAIN,
            weight_decay=WEIGHT_DECAY,
            class_weights=weights_tensor
        )
    except Exception as e: exit(f"Error initializing model/optimizer: {e} \n{traceback.format_exc()}")

    # --- Start Training ---
    print(f"\nStarting training ({'Top-N' if USE_TOP_N else 'All Norm.'} answers, Weighted={USE_WEIGHTS})...")
    try:
        train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, NUM_EPOCHS, device)
    except KeyboardInterrupt: print("\nTraining interrupted by user.")
    except Exception as e:
        print(f"\n!!! An unexpected error occurred during the main training loop: {e} !!!")
        traceback.print_exc()
    finally:
        print("--- Training script finished execution ---")

# ========================================
# --- End of main function ---
# ========================================

if __name__ == "__main__":
    main()