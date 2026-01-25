import os
import json
import argparse
from tqdm import tqdm
from PIL import Image

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

from models.clip_encoder import CLIPImageEncoder
from models.csg_model import CSGEncoder
from models.classifier import RealFakeClassifier
from utils.data_loader import get_dataloader

# ===================== GMM Modules =====================
try:
    from models.gmm_decoupler import ContentPrototypeDecoupler

    GMM_AVAILABLE = True
except ImportError:
    GMM_AVAILABLE = False
    print("Warning: GMM modules not available (ContentPrototypeDecoupler).")
    ContentPrototypeDecoupler = None


# =====================================================
# Metrics
# =====================================================
def compute_metrics(predictions, gts, probs):
    acc = accuracy_score(gts, predictions)
    prec = precision_score(gts, predictions)
    recall = recall_score(gts, predictions)
    f1 = f1_score(gts, predictions)
    ap = average_precision_score(gts, probs)

    # ----- Add AUROC -----
    try:
        auroc = roc_auc_score(gts, probs)
    except ValueError:
        auroc = 0.0

    gts = np.array(gts)
    preds = np.array(predictions)

    fake_mask = gts == 0
    real_mask = gts == 1

    fake_acc = accuracy_score(gts[fake_mask], preds[fake_mask]) if fake_mask.sum() > 0 else 0.0
    real_acc = accuracy_score(gts[real_mask], preds[real_mask]) if real_mask.sum() > 0 else 0.0

    return dict(
        accuracy=acc,
        precision=prec,
        recall=recall,
        f1=f1,
        ap=ap,
        auroc=auroc,  # <-- added
        fake_acc=fake_acc,
        real_acc=real_acc,
    )



# =====================================================
# Single-split Evaluate
# =====================================================
def eval_split(
    clip_encoder,
    csg_encoder,
    classifier,

    gmm_decoupler,
    loader,
    device,
    use_gmm,
    split_name="Test",
):
    clip_encoder.eval()
    csg_encoder.eval()
    classifier.eval()
    if gmm_decoupler is not None:
        gmm_decoupler.eval()

  
    if (not use_gmm) or (gmm_decoupler is None):
        print(f"[INFO] {split_name}: GMM disabled -> use raw s_mean for classification.")
        gmm_decoupler = None

    predictions, gts, probs = [], [], []

    with torch.no_grad():
        for batch_data in tqdm(loader, desc=f"Evaluating {split_name}"):
            # dataloader 
            if len(batch_data) == 5:
                images, labels, content_labels, paths, _ = batch_data
            elif len(batch_data) == 4:
                images, labels, content_labels, paths = batch_data
            else:
                images, labels, paths = batch_data[:3]
                content_labels = None

            images = images.to(device)
            labels = labels.to(device)
            if content_labels is not None:
                content_labels = content_labels.to(device)

            # --------- CLIP ---------
            pil_imgs = [Image.open(p).convert("RGB") for p in paths]
            clip_feat = clip_encoder(pil_imgs, captions=None)

            # --------- CSG encoder ---------
            s_mean, _, _, _ = csg_encoder(clip_feat)

            # --------- GMM pipeline ---------
            if use_gmm and (gmm_decoupler is not None) and (content_labels is not None):
                # h = s_mean 
                h =s_mean


         
                if hasattr(gmm_decoupler, "lambda_fair"):
                    lambda_fair_val = float(gmm_decoupler.lambda_fair.item())
                else:
                    lambda_fair_val = 0.0

               
                h_tilde, gamma, gmm_losses = gmm_decoupler(h, content_labels, lambda_fair_val)

     
                s_for_cls = h_tilde
            else:
                
                s_for_cls = s_mean

       
            logits = classifier(s_for_cls)
            p = torch.softmax(logits, dim=1, dtype=torch.float32)

            preds = torch.argmax(p, dim=1)

            predictions.extend(preds.cpu().numpy())
            gts.extend(labels.cpu().numpy())
            probs.extend(p[:, 1].cpu().numpy())


    metrics = compute_metrics(predictions, gts, probs)

    print("\n" + "=" * 60)
    print(f"{split_name} Results ({'GMM' if use_gmm else 'Baseline'})")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"{k:12s}: {v:.4f}")
    print("=" * 60 + "\n")

    return metrics


# =====================================================
# Main
# =====================================================
def main(args):
    import random, os
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); os.environ['PYTHONHASHSEED'] = str(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --------- Load checkpoint ---------
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {}) or {}

    use_gmm = ("gmm" in ckpt) and (ckpt["gmm"] is not None)
    print(f"[INFO] use_gmm from checkpoint = {use_gmm}")

    clip_model_name = ckpt_args.get("clip_model", args.clip_model)
    dim_s = ckpt_args.get("dim_s", args.dim_s)
    dim_v = ckpt_args.get("dim_v", args.dim_v)
    gmm_K = ckpt_args.get("gmm_K", args.gmm_K)

    print(f"[INFO] clip_model = {clip_model_name}")
    print(f"[INFO] dim_s = {dim_s}, dim_v = {dim_v}")
    if use_gmm:
        print(f"[INFO] gmm_K = {gmm_K}")

    # --------- Build models ---------
    clip_encoder = CLIPImageEncoder(clip_model_name, freeze=True).to(device)
    csg_encoder = CSGEncoder(
        dim_x=clip_encoder.dim_out,
        dim_s=dim_s,
        dim_v=dim_v,
       
        std_v1x_val=-1,
        std_s1vx_val=-1,
    ).to(device)
    classifier = RealFakeClassifier(dim_s, 2).to(device)

 
    gmm_decoupler = None

    if use_gmm:
        if not GMM_AVAILABLE:
            print("ERROR: GMM modules not installed, but checkpoint expects them.")
            return

        gmm_decoupler = ContentPrototypeDecoupler(dim_s=dim_s, K=gmm_K).to(device)
        gmm_decoupler.load_state_dict(ckpt["gmm"])

        if hasattr(gmm_decoupler, "lambda_fair"):
            print(f"[INFO] Loaded Î»_fair = {gmm_decoupler.lambda_fair.item()}")

    else:
        print("[INFO] No GMM in checkpoint -> run baseline mode.")

    # --------- Load backbone weights ---------
    csg_encoder.load_state_dict(ckpt["csg_encoder"])
    classifier.load_state_dict(ckpt["classifier"])

    if "clip" in ckpt:
        clip_encoder.load_state_dict(ckpt["clip"])
        print("[INFO] Loaded finetuned CLIP weights from checkpoint.")
    else:
        print("[INFO] Using pretrained CLIP only (no finetuned weights in checkpoint).")

    # =====================================================
    # Data loaders (image-only)
    # =====================================================
    print("\nLoading data... (image-only mode)")
    loaders = {}

    if args.eval_val:
        loaders["val"] = get_dataloader(
            args.data_root,
            "val",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            return_pil=False,
            use_captions=False,
        )

    if args.eval_test:
        loaders["test"] = get_dataloader(
            args.data_root,
            "test",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            return_pil=False,
            use_captions=False,
        )

    # =====================================================
    # Run evaluation
    # =====================================================
    all_metrics = {}
    for split_name, loader in loaders.items():
        all_metrics[split_name] = eval_split(
            clip_encoder=clip_encoder,
            csg_encoder=csg_encoder,
            classifier=classifier,
            gmm_decoupler=gmm_decoupler,
            loader=loader,
            device=device,
            use_gmm=use_gmm,
            split_name=split_name.capitalize(),
        )

    # =====================================================
    # Save results to JSON
    # =====================================================
    if args.save_results:
        out_path = args.checkpoint.replace(".pth", "_results.json")
        results = {
            "checkpoint": args.checkpoint,
            "epoch": ckpt.get("epoch", None),
            "mode": "gmm_decoupler" if use_gmm else "baseline",
            "clip_model": clip_model_name,
            "dim_s": dim_s,
            "dim_v": dim_v,
            "gmm_K": gmm_K if use_gmm else None,
            "metrics": all_metrics,
        }

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=4)

        print(f"\n[INFO] Results saved to {out_path}\n")

    return all_metrics


# =====================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="./data/cifake")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)

  
    parser.add_argument("--clip_model", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--dim_s", type=int, default=128)
    parser.add_argument("--dim_v", type=int, default=256)
    parser.add_argument("--gmm_K", type=int, default=5)

    parser.add_argument("--eval_val", action="store_true", default=True)
    parser.add_argument("--eval_test", action="store_true")
    parser.add_argument("--save_results", action="store_true")

    args = parser.parse_args()
    main(args)