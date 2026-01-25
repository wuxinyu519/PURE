import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor


class CLIPImageEncoder(nn.Module):
    def __init__(self, clip_model_name="openai/clip-vit-base-patch32", freeze=False):
        super().__init__()
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.processor = CLIPProcessor.from_pretrained(clip_model_name)
        
        if freeze:
            for param in self.clip_model.parameters():
                param.requires_grad = False
        else:
            for param in self.clip_model.parameters():
                param.requires_grad = True
        
        self.dim_out = self.clip_model.config.projection_dim
        self.freeze = freeze
    
    def forward(self, images, captions=None, return_text_embeds=False):
        """
        Args:
            images: PIL images or tensor
            captions: list of captions (optional, for training with text)
            return_text_embeds: if True, also return text embeddings
        Returns:
            image_embeds: [B, 512]
            text_embeds: [B, 512] (only if return_text_embeds=True)
        """
        if captions is not None:
            # Training mode: use both image and text for alignment
            inputs = self.processor(
                text=captions, 
                images=images, 
                return_tensors="pt", 
                padding=True,
                truncation=True,         
                max_length=77
            ).to(self.clip_model.device)
            
            outputs = self.clip_model(**inputs)
            image_embeds = outputs.image_embeds
            
            if return_text_embeds:
                text_embeds = outputs.text_embeds
                return image_embeds, text_embeds
            else:
                return image_embeds
        else:
            # Inference mode: only use image
            inputs = self.processor(
                images=images, 
                return_tensors="pt"
            ).to(self.clip_model.device)
            
            vision_outputs = self.clip_model.vision_model(
                pixel_values=inputs['pixel_values']
            )
            image_embeds = vision_outputs[1]
            image_embeds = self.clip_model.visual_projection(image_embeds)
        
            return image_embeds
    
    def compute_contrastive_loss(self, image_embeds, text_embeds, temperature=0.07):
        """
        Compute CLIP-style contrastive loss
        
        Args:
            image_embeds: [B, dim] normalized image embeddings
            text_embeds: [B, dim] normalized text embeddings
            temperature: temperature parameter for softmax
            
        Returns:
            contrastive_loss: scalar
        """
        # Normalize embeddings
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        
        # Compute similarity matrix
        logits = torch.matmul(image_embeds, text_embeds.t()) / temperature
        
        # Labels are diagonal (each image matches its text)
        batch_size = image_embeds.shape[0]
        labels = torch.arange(batch_size, device=image_embeds.device)
        
        # Symmetric loss (image-to-text + text-to-image)
        loss_i2t = nn.functional.cross_entropy(logits, labels)
        loss_t2i = nn.functional.cross_entropy(logits.t(), labels)
        
        contrastive_loss = (loss_i2t + loss_t2i) / 2
        
        return contrastive_loss