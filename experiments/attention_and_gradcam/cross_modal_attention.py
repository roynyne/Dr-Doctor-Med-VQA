#Modified Files
#Created cross_modal_attention
#Modified model run, med_vqa, text_encoder

import torch
import torch.nn as nn

class CrossModalAttention(nn.Module):
    def __init__(self, dim=512, num_heads=4, dropout=0.1):
        super(CrossModalAttention, self).__init__()

        self.text_to_image_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.image_to_text_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        #Old-new
        #self.text_norm = nn.LayerNorm(dim)
        #self.image_norm = nn.LayerNorm(dim)
        
        # Replace LayerNorm with Identity to test stability
        self.text_norm = nn.Identity()
        self.image_norm = nn.Identity()

    def forward(self, image_feats, text_feats, text_mask=None):
        """
        image_feats: (B, N_img, D)
        text_feats: (B, N_text, D)
        text_mask: (B, N_text) → Bool tensor (True for tokens to mask)
        """

        # Text attends to image
        t2i_attn, _ = self.text_to_image_attn(
            query=text_feats,
            key=image_feats,
            value=image_feats
        )
        t2i_out = self.text_norm(t2i_attn + text_feats)  # residual + norm

        # Image attends to text
        i2t_attn, _ = self.image_to_text_attn(
            query=image_feats,
            key=text_feats,
            value=text_feats,
            key_padding_mask=text_mask  # Optional: mask padding tokens
        )
        i2t_out = self.image_norm(i2t_attn + image_feats)

        return i2t_out, t2i_out  # (B, N_img, D), (B, N_text, D)