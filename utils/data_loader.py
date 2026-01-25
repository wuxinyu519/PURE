import os
import json
import re
import csv
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import torch


_GENIMAGE_LABEL_MAP = None
_GENIMAGE_NUM_CLASSES = None


def extract_content_label_from_path(path):
    """Extract content label from CIFAKE filename pattern like (5).png"""
    pattern = re.compile(r'\((\d+)\)')
    match = pattern.search(str(path))
    if match:
        label = int(match.group(1))
        if 0 <= label <= 9:
            return label
    return -1


def load_genimage_label_map(root_dir):
    """Load GenImage CSV labels with caching"""
    global _GENIMAGE_LABEL_MAP, _GENIMAGE_NUM_CLASSES
    if _GENIMAGE_LABEL_MAP is not None:
        return _GENIMAGE_LABEL_MAP, _GENIMAGE_NUM_CLASSES

    csv_candidates = [
        os.path.join(root_dir, "genimage_spurious_8k_balanced.csv"),
        os.path.join(os.path.dirname(root_dir), "genimage_spurious_8k_balanced.csv")
    ]
    csv_path = None
    for p in csv_candidates:
        if os.path.exists(p):
            csv_path = p
            break
    if csv_path is None:
        raise FileNotFoundError("genimage_spurious_8k_balanced.csv not found")

    rows = []
    all_classes = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
            all_classes.append(r["predicted_class"])

    class_names = sorted(list(set(all_classes)))
    name2idx = {n: i for i, n in enumerate(class_names)}

    label_map = {}
    for r in rows:
        filename = os.path.basename(r["image_path"])
        key = filename
        label_map[key] = name2idx[r["predicted_class"]]

    _GENIMAGE_LABEL_MAP = label_map
    _GENIMAGE_NUM_CLASSES = len(class_names)
    return _GENIMAGE_LABEL_MAP, _GENIMAGE_NUM_CLASSES


def load_dfdc_annotation(root_dir):
    """Load DFDC demographic annotations"""
    csv_path = os.path.join(root_dir, "../annotation_tone_dfdc.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"DFDC annotation CSV not found at: {csv_path}")

    meta_map = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            filename = os.path.basename(r["Image Path"])
            meta_map[filename] = {
                "gender": int(r["Predicted Gender"]),
                "age": int(r["Predicted Age"]),
                "skin_tone": int(r["Skin Tone"]),
                "intersection": int(r["Intersection"]),
                "target": int(r["Target"]),
                "domain": r["Domain"]
            }
    return meta_map


def load_dfdd_annotation(root_dir):
    """Load DFDD demographic annotations"""
    csv_path = os.path.join(root_dir, "../annotation_tone_dfdd.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"DFDD annotation CSV not found at: {csv_path}")

    meta_map = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            filename = os.path.basename(r["Image Path"])
            meta_map[filename] = {
                "gender": int(r["Predicted Gender"]),
                "age": int(r["Predicted Age"]),
                "skin_tone": int(r["Skin Tone"]),
                "intersection": int(r["Intersection"]),
                "target": int(r["Target"]),
                "domain": r["Domain"]
            }
    return meta_map


class CIFakeDataset(Dataset):
    """Unified dataset for CIFAKE, GenImage, DFDC, and DFDD"""
    
    def __init__(
        self, 
        root_dir, 
        split='train', 
        transform=None, 
        return_pil=False, 
        use_captions=True
    ):
        self.root_dir = root_dir
        self.split = split
        self.return_pil = return_pil
        self.use_captions = use_captions
        
        # Auto-detect dataset type from path
        self.is_cifake = 'cifake' in root_dir.lower()
        self.is_genimage = 'genimage' in root_dir.lower()
        self.is_dfdc = 'dfdc' in root_dir.lower()
        self.is_dfdd = 'dfdd' in root_dir.lower()

        # Default transforms
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

        # Load captions if they exist
        self.captions_dict = {}
        if use_captions:
            caption_file = os.path.join(root_dir, f'{split}_captions.json')
            if os.path.exists(caption_file):
                with open(caption_file, 'r') as f:
                    data = json.load(f)
                for item in data:
                    self.captions_dict[item['image_path']] = item
            else:
                self.use_captions = False

        # Load dataset-specific metadata
        if self.is_genimage:
            label_map, num_classes = load_genimage_label_map(root_dir)

        if self.is_dfdc:
            self.dfdc_meta_map = load_dfdc_annotation(root_dir)

        if self.is_dfdd:
            self.dfdd_meta_map = load_dfdd_annotation(root_dir)

        # Build sample list
        self.samples = []
        self.labels = []
        self.content_labels = []

        split_dir = os.path.join(root_dir, split)
        fake_dir = os.path.join(split_dir, 'FAKE')
        real_dir = os.path.join(split_dir, 'REAL')

        # Process fake images
        for fname in os.listdir(fake_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                full_path = os.path.join(fake_dir, fname)
                self.samples.append(full_path)
                self.labels.append(0)

                # Get content label based on dataset type
                if self.is_genimage:
                    content_label = label_map[fname]
                elif self.is_dfdc:
                    content_label = self.dfdc_meta_map[fname]["skin_tone"]
                elif self.is_dfdd:
                    content_label = self.dfdd_meta_map[fname]["skin_tone"]
                else:
                    content_label = extract_content_label_from_path(fname)

                self.content_labels.append(content_label)

        # Process real images
        for fname in os.listdir(real_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                full_path = os.path.join(real_dir, fname)
                self.samples.append(full_path)
                self.labels.append(1)

                if self.is_genimage:
                    content_label = label_map[fname]
                elif self.is_dfdc:
                    content_label = self.dfdc_meta_map[fname]["skin_tone"]
                elif self.is_dfdd:
                    content_label = self.dfdd_meta_map[fname]["skin_tone"]
                else:
                    content_label = extract_content_label_from_path(fname)

                self.content_labels.append(content_label)

        # Calculate number of content classes
        if self.is_genimage:
            self.num_classes = _GENIMAGE_NUM_CLASSES
        elif self.is_dfdc:
            self.num_classes = len(set([m["skin_tone"] for m in self.dfdc_meta_map.values()]))
        elif self.is_dfdd:
            self.num_classes = len(set([m["skin_tone"] for m in self.dfdd_meta_map.values()]))
        else:
            valid = [c for c in self.content_labels if c >= 0]
            self.num_classes = len(set(valid)) if valid else 10
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        content_label = self.content_labels[idx]

        pil_image = Image.open(img_path).convert('RGB')

        caption = None
        if self.use_captions:
            rel_path = os.path.relpath(img_path, self.root_dir)
            if rel_path in self.captions_dict:
                caption = self.captions_dict[rel_path]['formatted_caption']

        if self.return_pil:
            return pil_image, label, content_label, img_path, caption
        else:
            return (
                self.transform(pil_image), 
                label, 
                content_label, 
                img_path,
                caption
            )


def get_dataloader(
    data_root, 
    split='train', 
    batch_size=32, 
    num_workers=4, 
    shuffle=True, 
    return_pil=False,
    use_captions=True
):
    """Create PyTorch DataLoader for the dataset"""
    dataset = CIFakeDataset(
        data_root, 
        split=split, 
        return_pil=return_pil,
        use_captions=use_captions
    )
    
    def collate_fn(batch):
        images = torch.stack([b[0] for b in batch])
        labels = torch.tensor([b[1] for b in batch])
        content_labels = torch.tensor([b[2] for b in batch])
        paths = [b[3] for b in batch]
        captions = [b[4] for b in batch]
        return images, labels, content_labels, paths, captions
    
    return DataLoader(
        dataset, 
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )