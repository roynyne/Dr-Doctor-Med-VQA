# Inside model/med_vqa.py

import torch
import torch.nn as nn
from torchvision import models
from transformers import AutoModel
# ... other imports

class MedVQA(nn.Module):
    def __init__(self, num_classes,
                 proj_dim=512, # <--- Make sure this is present
                 text_model_name="TEXT_MODEL_NAME",
                 fusion_hidden_dim=1024): # Hidden dim for the MLP *after* fusion

        super(MedVQA, self).__init__()
        self.num_classes = num_classes

        # --- Image Encoder ---
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        resnet_output_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        # --- Project Image Features to proj_dim ---
        self.image_proj = nn.Linear(resnet_output_dim, proj_dim)
        # --- ---

        # --- Text Encoder ---
        self.text_model = AutoModel.from_pretrained(text_model_name)
        text_feat_dim = self.text_model.config.hidden_size
        # --- Project Text Features to proj_dim ---
        self.text_proj = nn.Linear(text_feat_dim, proj_dim)
        
        fusion_input_dim = proj_dim * 3

        self.fusion_fc = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.output_fc = nn.Linear(fusion_hidden_dim, num_classes)

    def forward(self, images, input_ids, attention_mask):
        # --- Image Processing ---
        try:
            img_features_resnet = self.resnet(images)
            img_features = self.image_proj(img_features_resnet) # Project image features
        except Exception as e:
             print(f"Error image processing: {e}"); return torch.full(...) # Error handling

        # --- Text Processing ---
        try:
            text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
            text_features_cls = text_outputs.last_hidden_state[:, 0, :] # CLS token
            text_features = self.text_proj(text_features_cls) # Project text features
        except Exception as e:
             print(f"Error text processing: {e}"); return torch.full(...) # Error handling

        
        fused_elementwise = img_features * text_features

        
        combined_features = torch.cat((img_features, text_features, fused_elementwise), dim=1)


        # --- Pass through fusion MLP ---
        try:
            fused_output = self.fusion_fc(combined_features)
        except Exception as e:
             print(f"Error fusion MLP: {e}"); return torch.full(...) # Error handling

        # --- Classification ---
        output_logits = self.output_fc(fused_output)

        return output_logits