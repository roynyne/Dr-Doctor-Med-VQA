# data_pipeline/med_vqa_datasets.py
import os
import json
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image, UnidentifiedImageError # Import specific error for bad images
import logging
from collections import Counter
import re # For normalization helper
import traceback 


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Answer Normalization Helper ---
import re # Ensure re is imported

def normalize_answer(answer):
    """
    Normalizes an answer string: lowercase, strips whitespace,
    removes punctuation, maps synonyms, and standardizes terms.
    """
    if answer is None:
        return None

    # Start with converting to string, lowercasing, and stripping whitespace
    ans_str = str(answer).lower().strip()

    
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

# --- Dataset Class ---
class MedVQADataset(Dataset):
    def __init__(self, annotations, image_path, text_tokenizer, ans2label, transform=None, max_seq_len=128,
                 # Args for Top-N logic (set to None if not using Top-N)
                 top_n_answers_set=None, other_token="[Other]"):
        """
        Args:
            annotations (list): List of annotation dicts. MUST contain pre-normalized 'answer' key.
            image_path (str): Path to the directory containing images.
            text_tokenizer: Pre-initialized tokenizer (e.g., from Hugging Face).
            ans2label (dict): The FINAL mapping from answer string to label index.
                                (This map contains either all normalized answers or Top-N + Other).
            transform (callable, optional): Torchvision transforms for images. Defaults to None.
            max_seq_len (int): Max sequence length for tokenizer. Defaults to 128.
            top_n_answers_set (set, optional): A set containing the Top-N answer strings.
                                              If provided, enables Top-N + Other logic. Defaults to None.
            other_token (str): The string used for the 'Other' category in ans2label map.
                                Defaults to "[Other]". Used only if top_n_answers_set is provided.
        """
        self.annotations = annotations
        self.image_path = image_path
        self.text_tokenizer = text_tokenizer
        self.ans2label = ans2label # Final map
        self.img_transform = transform
        self.max_seq_len = max_seq_len
        self.num_classes = len(ans2label)
        # Store these for __getitem__ lookup if using Top-N
        self.top_n_answers_set = top_n_answers_set
        # Get the index for [Other] only if using Top-N logic
        self.other_label = ans2label.get(other_token, -1) if self.top_n_answers_set is not None else -1
        if self.top_n_answers_set is not None and self.other_label == -1 and len(set(a.get("answer") for a in annotations if a.get("answer") is not None)) > len(top_n_answers_set):
            logging.warning(f"Top-N logic is active, but the other_token '{other_token}' was not found in the final ans2label map! Check map generation.")


    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        # Use the annotation directly (assuming it was pre-normalized in train.py)
        sample = self.annotations[index]
        image_name = sample.get("image_name", "")
        question = str(sample.get("question", ""))
        # 'answer' key should hold the normalized answer string or None
        answer_str = sample.get("answer")
        img_full_path = os.path.join(self.image_path, image_name)

        # 1. Load and transform image - USE RGB
        try:
            if not image_name:
                raise ValueError("Missing image_name in annotation")
            if not os.path.exists(img_full_path):
                # Log error but return None to skip this sample
                logging.error(f"Index {index}: Image file not found: {img_full_path}")
                return None

            # --- Convert to RGB for ResNet ---
            image = Image.open(img_full_path).convert("RGB")

            if self.img_transform:
                image = self.img_transform(image)
            # Check shape after transform if necessary (should be 3, H, W)
            if image.shape[0] != 3:
               logging.warning(f"Index {index}: Image {image_name} has {image.shape[0]} channels after transform, expected 3. Skipping.")
               return None

        except FileNotFoundError:
             # Path check failed earlier
             return None
        except UnidentifiedImageError:
             logging.error(f"Index {index}: Cannot identify image file (corrupted?): {img_full_path}")
             return None
        except ValueError as e: # Catch missing image name
             logging.error(f"Index {index}: Image loading ValueError: {e}")
             return None
        except Exception as e:
            # Catch other PIL or transform errors
            logging.error(f"Error loading/transforming image {image_name} at index {index}: {e}")
            traceback.print_exc() # Print full traceback for unexpected errors
            return None

        # 2. Tokenize question
        try:
            if not question: # Handle empty question string
                 logging.warning(f"Index {index}: Empty question string.")
                 # Let tokenizer handle it, maybe replace with placeholder later if needed

            question_enc = self.text_tokenizer(
                question, max_length=self.max_seq_len, padding="max_length",
                truncation=True, return_tensors="pt", add_special_tokens=True
            )
            if question_enc["input_ids"].numel() == 0:
                 logging.error(f"Index {index}: Tokenization resulted in empty tensors.")
                 return None

            q_ids = question_enc["input_ids"].squeeze(0)
            q_mask = question_enc["attention_mask"].squeeze(0)
        except Exception as e:
             logging.error(f"Error tokenizing question index {index}: {e}")
             traceback.print_exc()
             return None

        # 3. Get answer label
        answer_label = -1 # Default to ignore index
        if answer_str is not None: # Check if normalized answer exists
            if self.top_n_answers_set is not None: # Using Top-N logic
                if answer_str in self.top_n_answers_set:
                    # It's one of the Top-N, get its specific label
                    answer_label = self.ans2label.get(answer_str, -1) # Should exist in map
                    if answer_label == -1: # Should not happen if map built correctly
                         logging.error(f"Logic Error: Top-N answer '{answer_str}' not found in final map! Index: {index}")
                else:
                    # It's not in Top-N, assign the [Other] label
                    answer_label = self.other_label # Use pre-fetched index
                    if answer_label == -1: # Should not happen if map built correctly
                        logging.error(f"Logic Error: Other token '{self.other_label}' not found in map! Index: {index}")

            else: # Using all (normalized) answers logic
                 answer_label = self.ans2label.get(answer_str, -1)
                 # Only warn if not using Top-N, as missing answers are expected to map to Other otherwise
                 if answer_label == -1:
                     logging.warning(f"Answer '{answer_str}' not found in 'all answers' map. Index: {index}. Assigning label -1.")

        # If answer_str was None, answer_label remains -1

        answer_enc = torch.tensor(answer_label, dtype=torch.long)

        # 4. Return dict
        return {
            "image": image,
            "question_ids": q_ids,
            "question_mask": q_mask,
            "answer_label": answer_enc,
            "index": torch.tensor(index, dtype=torch.long)
        }


# --- Collate function (Keep robust version) ---
def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch: return None
    try:
        images = torch.stack([item["image"] for item in batch])
        question_ids = torch.stack([item["question_ids"] for item in batch])
        question_masks = torch.stack([item["question_mask"] for item in batch])
        answer_label = torch.stack([item["answer_label"] for item in batch])
        indices = torch.stack([item["index"] for item in batch])
        return {
            "image": images, "question_ids": question_ids, "question_mask": question_masks,
            "answer_label": answer_label, "indices": indices
        }
    except RuntimeError as e:
        logging.error(f"Error during collate_fn (likely tensor stacking issue): {e}")
        for i, item in enumerate(batch): logging.error(f" Item {i} shapes: img={item['image'].shape}, q_ids={item['question_ids'].shape}, q_mask={item['question_mask'].shape}")
        return None
    except Exception as e:
        logging.error(f"Unexpected error during collate_fn: {e}")
        return None


# --- Mapping Function for ALL (Normalized) Answers ---
def map_answer_to_label_original(annotations, save_dir=".", force_rebuild=False):
    """ Creates/loads mappings for ALL unique answers found in annotations. """
    # Assumes 'answer' in annotations is already normalized string or None
    ans2label_path = os.path.join(save_dir, 'all_ans2label.json')
    label2ans_path = os.path.join(save_dir, 'all_label2ans.json')

    if not force_rebuild and os.path.exists(ans2label_path) and os.path.exists(label2ans_path):
        try:
            logging.info(f"Loading ALL answer mappings from {save_dir} using {ans2label_path}")
            with open(ans2label_path, 'r', encoding='utf-8') as f: answer2label = json.load(f) # Specify encoding
            with open(label2ans_path, 'r', encoding='utf-8') as f: label2answer_str_keys = json.load(f) # Specify encoding
            label2answer = {int(k): v for k, v in label2answer_str_keys.items()}
            logging.info(f"Loaded {len(answer2label)} answer mappings.")
            return answer2label, label2answer
        except Exception as e:
            logging.error(f"Error loading 'all' mapping files: {e}. Rebuilding.")

    logging.info("Building mapping for ALL unique answers...")
    answers = set()
    for sample in annotations:
        ans = sample.get("answer") # Should be normalized string or None
        if ans is not None: # Only add non-None answers
            answers.add(ans)

    if not answers:
        logging.error("No valid answers found to build mapping.")
        return {}, {}

    sorted_answers = sorted(list(answers))
    answer2label = {answer: label for label, answer in enumerate(sorted_answers)}
    label2answer = {label: answer for answer, label in answer2label.items()}
    logging.info(f"Created mapping for {len(answer2label)} unique answers.")

    # Save mappings
    try:
        os.makedirs(save_dir, exist_ok=True)
        with open(ans2label_path, 'w', encoding='utf-8') as f: json.dump(answer2label, f, indent=2, ensure_ascii=False) # Add encoding
        label2answer_str_keys = {str(k): v for k, v in label2answer.items()}
        with open(label2ans_path, 'w', encoding='utf-8') as f: json.dump(label2answer_str_keys, f, indent=2, ensure_ascii=False) # Add encoding
        logging.info(f"Saved ALL answer mappings to {save_dir}")
    except Exception as e:
        logging.error(f"Error saving 'all' mapping files: {e}")

    return answer2label, label2answer

# --- Mapping Function for Top-N + Other ---
def map_answer_to_label_top_n(annotations, save_dir=".", force_rebuild=False, top_n=100, other_token="[Other]"):
    """ Creates/loads mappings for Top-N + Other based on normalized answers. """
    # Assumes 'answer' in annotations is already normalized string or None
    ans2label_path = os.path.join(save_dir, f'top{top_n}_ans2label.json')
    label2ans_path = os.path.join(save_dir, f'top{top_n}_label2ans.json')

    if not force_rebuild and os.path.exists(ans2label_path) and os.path.exists(label2ans_path):
        try:
            logging.info(f"Loading Top-{top_n} answer mappings from {save_dir} using {ans2label_path}")
            with open(ans2label_path, 'r', encoding='utf-8') as f: answer2label = json.load(f)
            with open(label2ans_path, 'r', encoding='utf-8') as f: label2answer_str_keys = json.load(f)
            label2answer = {int(k): v for k, v in label2answer_str_keys.items()}
            top_answers_set = set(ans for ans in answer2label.keys() if ans != other_token)
            logging.info(f"Loaded {len(answer2label)} Top-{top_n} mappings.")
            # Add check for other_token existence after loading
            if other_token not in answer2label and len(top_answers_set) < top_n:
                 logging.warning(f"Loaded map, but other_token '{other_token}' missing unexpectedly.")
            return answer2label, label2answer, top_answers_set
        except Exception as e:
            logging.error(f"Error loading Top-{top_n} files: {e}. Rebuilding.")

    logging.info(f"Building Top-{top_n} answer mappings...")
    answer_counts = Counter()
    for sample in annotations:
        ans = sample.get("answer") # Normalized answer or None
        if ans is not None:
            answer_counts[ans] += 1

    if not answer_counts:
         logging.error("No valid answers found.")
         return {}, {}, set()

    # Determine Top-N answers
    actual_top_n = min(top_n, len(answer_counts))
    if actual_top_n <= 0:
        logging.error("top_n value resulted in 0 answers.")
        return {}, {}, set()
    top_answers_freq = answer_counts.most_common(actual_top_n)
    top_answers_set = set(ans for ans, freq in top_answers_freq)
    logging.info(f"Identified Top-{actual_top_n} answers. Most common: {top_answers_freq[:5]}")

    # Create final vocabulary: Top-N + Other (if necessary)
    final_vocab = sorted(list(top_answers_set)) # Sort Top-N alphabetically
    add_other = len(answer_counts) > actual_top_n # Check if there are answers outside the top N
    if add_other:
        final_vocab.append(other_token)
        logging.info(f"Adding '{other_token}' category.")

    # Create mappings
    answer2label = {answer: label for label, answer in enumerate(final_vocab)}
    label2answer = {label: answer for answer, label in answer2label.items()}
    num_final_classes = len(answer2label)
    logging.info(f"Created Top-{top_n} mapping with {num_final_classes} classes.")

    # Save mappings
    try:
        os.makedirs(save_dir, exist_ok=True)
        with open(ans2label_path, 'w', encoding='utf-8') as f: json.dump(answer2label, f, indent=2, ensure_ascii=False)
        label2answer_str_keys = {str(k): v for k, v in label2answer.items()}
        with open(label2ans_path, 'w', encoding='utf-8') as f: json.dump(label2answer_str_keys, f, indent=2, ensure_ascii=False)
        logging.info(f"Saved Top-{top_n} mappings to {save_dir}")
    except Exception as e:
        logging.error(f"Error saving Top-{top_n} files: {e}")

    return answer2label, label2answer, top_answers_set


# --- Main block for testing ---
if __name__ == '__main__':
    from transformers import AutoTokenizer
    # Define paths relative to this file's location
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
    DATASET_PATH = os.path.join(PROJECT_ROOT, "data/vqa")
    IMAGE_PATH = os.path.join(DATASET_PATH, "image")
    ANNOTATION_FILE = os.path.join(DATASET_PATH, "question-answer.json")
    
    MAPPING_SAVE_DIR = os.path.join(PROJECT_ROOT, "models") # Example: Save maps near models

    print("--- Running Dataset Sanity Check ---")
    if not os.path.exists(ANNOTATION_FILE): exit(f"Annotation file not found: {ANNOTATION_FILE}")

    # 1. Load Original Annotations
    try:
        with open(ANNOTATION_FILE, "r", encoding='utf-8') as file: original_annotations = json.load(file)
        print(f"Original Samples: {len(original_annotations)}")
    except Exception as e:
        exit(f"Error loading annotations: {e}")

    # 2. Normalize Answers
    annotations = []
    for sample in original_annotations:
        normalized_ans = normalize_answer(sample.get("answer"))
        new_sample = sample.copy()
        new_sample['answer'] = normalized_ans
        annotations.append(new_sample)
    print("Normalized answers for testing.")

    # 3. Choose Mapping Strategy for Test
    use_top_n_test = True
    TOP_N_VALUE = 100
    OTHER_TOKEN = "[Other]"

    # --- Force Rebuild for Test ---
    print("Forcing rebuild of mapping files for test...")
    if use_top_n_test:
        map_func = map_answer_to_label_top_n
        ans2label_path_test = os.path.join(MAPPING_SAVE_DIR, f'top{TOP_N_VALUE}_ans2label.json')
        label2ans_path_test = os.path.join(MAPPING_SAVE_DIR, f'top{TOP_N_VALUE}_label2ans.json')
    else:
        map_func = map_answer_to_label_original
        ans2label_path_test = os.path.join(MAPPING_SAVE_DIR, 'all_ans2label.json')
        label2ans_path_test = os.path.join(MAPPING_SAVE_DIR, 'all_label2ans.json')
    if os.path.exists(ans2label_path_test): os.remove(ans2label_path_test)
    if os.path.exists(label2ans_path_test): os.remove(label2ans_path_test)
    # --- ---

    # 4. Create Mappings
    top_answers_set = None
    if use_top_n_test:
        ans2label, label2ans, top_answers_set = map_func(
            annotations, save_dir=MAPPING_SAVE_DIR, force_rebuild=True,
            top_n=TOP_N_VALUE, other_token=OTHER_TOKEN
        )
    else:
        ans2label, label2ans = map_func(
            annotations, save_dir=MAPPING_SAVE_DIR, force_rebuild=True
        )
    if not ans2label: exit("Failed to create final mappings.")
    print(f"Number of final classes in test map: {len(ans2label)}")

    # 5. Initialize Tokenizer and Transforms (RGB)
    image_transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    try:
        text_tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
    except Exception as e: exit(f"Tokenizer error: {e}")

    # 6. Create Dataset Instance
    dataset = MedVQADataset(
        annotations, IMAGE_PATH, text_tokenizer, ans2label,
        transform=image_transform, max_seq_len=128,
        top_n_answers_set=top_answers_set, # Pass set if using Top-N
        other_token=OTHER_TOKEN # Pass token if using Top-N
    )

    # 7. Test Sample 0
    if len(dataset) > 0:
        print("\nTesting Sample 0:")
        # Check multiple samples in case the first one fails loading
        tested_sample = False
        for i in range(min(5, len(dataset))): # Test first 5 samples
             sample_item = dataset[i]
             if sample_item:
                original_norm_ans = annotations[i].get('answer')
                final_label = sample_item['answer_label'].item()
                print(f"--- Sample Index {i} ---")
                print(f"  Original Normalized Answer: {original_norm_ans}")
                print(f"  Final Label Index: {final_label}")
                if final_label != -1: print(f"  Label maps back to: {label2ans.get(final_label, '[Error]')}")
                print(f"  Image Shape: {sample_item['image'].shape}") # Should be [3, 224, 224]
                tested_sample = True
                break # Stop after first successful sample
             else:
                 print(f"  Sample {i} failed to load.")
        if not tested_sample:
             print("Could not load any of the first samples for testing.")


    # 8. Test DataLoader
    if len(dataset) > 0:
        print("\nTesting DataLoader (Batch Size 4):")
        # Use num_workers=0 for easier debugging in main thread
        dataloader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn, shuffle=False, num_workers=0)
        try:
            batch = next(iter(dataloader))
            if batch:
                print(f"  Image Batch Shape: {batch['image'].shape}")
                print(f"  Labels: {batch['answer_label']}")
                print("DataLoader test batch loaded successfully.")
            else: print("DataLoader failed to produce first batch (check error logs).")
        except StopIteration:
             print("DataLoader is empty (all samples failed?).")
        except Exception as e:
             print(f"DataLoader iteration error: {e}")
             traceback.print_exc()

    print("\n--- Sanity Check Finished ---")