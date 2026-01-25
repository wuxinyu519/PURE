import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image


class CaptionGenerator:
    def __init__(self, blip_model_name="Salesforce/blip-image-captioning-base"):
        self.device = "cuda"
        print(f"Loading BLIP on {self.device}...")
        
        self.processor = BlipProcessor.from_pretrained(blip_model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(
            blip_model_name,
            use_safetensors=True
        )
        
        self.model.to(self.device)
        self.model.eval()
        print(f"BLIP loaded on {self.device}")
    
    def generate_caption(self, image):
        try:
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            inputs = self.processor(image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                out = self.model.generate(**inputs, max_length=50)
            
            caption = self.processor.decode(out[0], skip_special_tokens=True)
            del inputs, out
            
            return caption
        except Exception as e:
            print(f"Caption error: {e}")
            raise
    
    def format_caption(self, caption, label):
        label_text = "real" if label == 1 else "fake"
        return f"A {label_text} photo of {caption}"