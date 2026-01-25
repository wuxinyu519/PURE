"""
train.py 
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score

from models.clip_encoder import CLIPImageEncoder
from models.csg_model import CSGEncoder, CSGDecoder
from models.classifier import RealFakeClassifier
from utils.data_loader import get_dataloader

try:
    from models.gmm_decoupler import ContentPrototypeDecoupler
    GMM_AVAILABLE = True
except ImportError:
    GMM_AVAILABLE = False
    print("Warning: GMM module not available")


# ====================== Metric / Utils ======================
def compute_metrics(preds, gts, probs):
    acc = accuracy_score(gts, preds)
    prec = precision_score(gts, preds)
    recall = recall_score(gts, preds)
    f1 = f1_score(gts, preds)
    ap = average_precision_score(gts, probs)

    gts_np = np.array(gts)
    preds_np = np.array(preds)

    fake_mask = gts_np == 0
    real_mask = gts_np == 1

    fake_acc = accuracy_score(gts_np[fake_mask], preds_np[fake_mask]) if fake_mask.sum() > 0 else 0.0
    real_acc = accuracy_score(gts_np[real_mask], preds_np[real_mask]) if real_mask.sum() > 0 else 0.0

    return dict(
        accuracy=acc, precision=prec, recall=recall,
        f1=f1, ap=ap, fake_acc=fake_acc, real_acc=real_acc
    )


def kl_divergence_normal(mu, logvar):
    return 0.5 * torch.mean(torch.exp(logvar) + mu**2 - 1 - logvar, dim=-1)


def csg_independence_loss(s, v):
    if s.size(0) <= 1:
        return torch.tensor(0., device=s.device)
    s_centered = s - s.mean(dim=0, keepdim=True)
    v_centered = v - v.mean(dim=0, keepdim=True)
    cov = (s_centered.T @ v_centered) / (s.size(0) - 1)
    return torch.norm(cov, p='fro')


# ====================== Forward ======================
def forward_pass(
    images, labels, content_labels, paths, captions,
    clip_enc, csg_enc, csg_dec, classifier, gmm,
    device, args, training=True, epoch=1,
):

    # 1. CLIP embedding + Contrastive Loss
    pil_imgs = [Image.open(p).convert('RGB') for p in paths]
    
    clip_loss = torch.tensor(0., device=device)
    
    # ========= CLIPImageEncoder =========
    with torch.no_grad() if args.freeze_clip or not training else torch.enable_grad():
        if training and captions is not None and not args.freeze_clip and args.w_clip > 0:
            clip_emb, text_emb = clip_enc(pil_imgs, captions, return_text_embeds=True)
            
            clip_loss = clip_enc.compute_contrastive_loss(
                clip_emb, text_emb, 
                temperature=args.clip_temperature
            )
        else:
            #–image embeddings
            clip_emb = clip_enc(pil_imgs, captions=None)

    # 2. CSG encoding
    s_mean, s_std, v_mean, v_std = csg_enc(clip_emb)
    s_logvar = 2 * torch.log(s_std + 1e-8)
    v_logvar = 2 * torch.log(v_std + 1e-8)

    s = s_mean + s_std * torch.randn_like(s_mean) if training else s_mean
    v = v_mean + v_std * torch.randn_like(v_mean) if training else v_mean

    kl_loss = (
        kl_divergence_normal(s_mean, s_logvar) +
        kl_divergence_normal(v_mean, v_logvar)
    ).mean()

    # ----------- GMM content decoupling ------------
    gmm_losses = {}
    h = h_tilde = None

    if args.use_gmm and gmm is not None and epoch > args.warmup_epochs:
        # Use s directly for GMM
        h = s

        # project into canonical content prototype space (with dual λ_2)
        h_tilde, gamma, gmm_losses = gmm(h, content_labels, 0.1)

        h_tilde = h_tilde + (h - h.detach())

        # -------- classifier uses h_tilde (fair content representation) --------
        s_for_cls = h_tilde  # Use c̃ as in FLAIR paper (Eq. 6)

        # -------- decoder uses original s (image reconstruction must not change) --------
        s_for_recon = s

    else:
        # warmup or no GMM
        s_for_cls = s
        s_for_recon = s
        gmm_losses = {
            'gmm_consistency': torch.tensor(0., device=device),
            'gmm_recon': torch.tensor(0., device=device),
            'gmm_nll': torch.tensor(0., device=device),
            'total': torch.tensor(0., device=device)
        }

    # ----------- classification (on h_tilde or s) -------------
    logits = classifier(s_for_cls)
    cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)(logits, labels)

    # ----------- image reconstruction: decoder(s, v) -----------
    recon_loss = nn.SmoothL1Loss(beta=0.1)(csg_dec(s_for_recon, v), images)

    # ----------- optional losses -----------
    csg_loss = torch.tensor(0., device=device)
    if not args.use_gmm and args.w_csg > 0:
        csg_loss = csg_independence_loss(s, v)

    # ----------- total loss -----------
    loss = (
        args.w_cls * cls_loss +
        args.w_recon * recon_loss +
        args.w_kl * kl_loss +
        args.w_clip * clip_loss  #CLIP loss
    )

    # ----------- predictions -----------
    probs = torch.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)

    # =========CLIP loss =========
    losses = {
        'total': loss.item(),
        'cls': cls_loss.item(),
        'recon': recon_loss.item(),
        'kl': kl_loss.item(),
        'clip': clip_loss.item(),  #CLIP loss
        'gmm_consistency': gmm_losses['gmm_consistency'].item(),
        'gmm_recon': gmm_losses['gmm_recon'].item(),
        'gmm_nll': gmm_losses['gmm_nll'].item(),
    }

    return (
        loss, losses, preds, probs,
        gamma if 'gamma' in locals() else None,
        s_for_cls,
        s,
        h_tilde,
        None,
        h
    )


# ====================== Train / Val ======================
def train_epoch(models, loader, opt, device, epoch, args):
    clip_enc, csg_enc, csg_dec, clf, gmm = models

    clip_enc.eval() if args.freeze_clip else clip_enc.train()
    csg_enc.train()
    csg_dec.train()
    clf.train()
    if gmm:
        gmm.train()

    total = {k: 0.0 for k in ['total', 'cls', 'recon', 'kl', 'clip',
                              'align', 'csg', 'gmm_consistency', 'gmm_nll', 'gmm_recon']}
    preds, gts, probs = [], [], []

    last_s_raw = None
    last_s_content = None
    last_residual = None
    last_gamma = None

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for batch_data in pbar:
        if len(batch_data) == 5:
            imgs, labels, content_labels, paths, caps = batch_data
        elif len(batch_data) == 4:
            imgs, labels, content_labels, paths = batch_data
            caps = None
        else:
            imgs, labels, content_labels, paths = batch_data[:4]
            caps = None

        imgs = imgs.to(device)
        labels = labels.to(device)
        content_labels = content_labels.to(device)

        (
            loss,
            loss_dict,
            pred,
            prob,
            gamma,
            s_for_cls,
            s_raw,
            h_tilde,
            h_residual,
            h,
        ) = forward_pass(
            imgs, labels, content_labels, paths, caps,
            clip_enc, csg_enc, csg_dec, clf, gmm,
            device, args, training=True, epoch=epoch
        )

        opt.zero_grad()
        loss.backward()
        opt.step()

        for k in total:
            total[k] += loss_dict.get(k, 0.0)

        preds.extend(pred.detach().cpu().numpy())
        gts.extend(labels.detach().cpu().numpy())
        probs.extend(prob[:, 1].detach().cpu().numpy())

        last_s_raw = s_raw.detach()
        if h_tilde is not None:
            last_s_content = h_tilde.detach()
        if h_residual is not None:
            last_residual = h_residual.detach()
        if gamma is not None:
            last_gamma = gamma.detach()

        pbar.set_postfix(
            loss=f"{loss_dict['total']:.3f}", 
            cls=f"{loss_dict['cls']:.3f}",
            clip=f"{loss_dict['clip']:.3f}"  #CLIP loss
        )

    metrics = compute_metrics(preds, gts, probs)
    avg_losses = {k: v / len(loader) for k, v in total.items()}

    # GMM
    gmm_stats = {}
    if args.use_gmm:
        if last_s_raw is not None:
            gmm_stats['s_raw_mean'] = float(last_s_raw.mean().cpu().item())
            gmm_stats['s_raw_std'] = float(last_s_raw.std().cpu().item())
        if last_s_content is not None:
            gmm_stats['s_tilde_mean'] = float(last_s_content.mean().cpu().item())
            gmm_stats['s_tilde_std'] = float(last_s_content.std().cpu().item())
        if last_residual is not None:
            gmm_stats['residual_mean'] = float(last_residual.mean().cpu().item())
            gmm_stats['residual_std'] = float(last_residual.std().cpu().item())
        if last_gamma is not None:
            gmm_stats['gamma_mean'] = last_gamma.mean(dim=0).cpu().numpy().tolist()

    return avg_losses, metrics, gmm_stats


@torch.no_grad()
def validate(models, loader, device, args):
    for m in models:
        if m:
            m.eval()

    total = {k: 0.0 for k in ['total', 'cls', 'recon', 'kl', 'clip', 'csg']}
    preds, gts, probs = [], [], []

    for batch_data in tqdm(loader, desc="Validating"):
        if len(batch_data) == 5:
            imgs, labels, content_labels, paths, caps = batch_data
        elif len(batch_data) == 4:
            imgs, labels, content_labels, paths = batch_data
            caps = None
        else:
            imgs, labels, content_labels, paths = batch_data[:4]
            caps = None

        imgs = imgs.to(device)
        labels = labels.to(device)
        content_labels = content_labels.to(device)

        loss, ld, p, pr, *_ = forward_pass(
            imgs, labels, content_labels, paths, caps,
            *models, device, args, training=False, epoch=999
        )

        for k in total:
            total[k] += ld.get(k, 0.0)

        preds.extend(p.cpu().numpy())
        gts.extend(labels.cpu().numpy())
        probs.extend(pr[:, 1].cpu().numpy())

    avg_losses = {k: v / len(loader) for k, v in total.items()}
    metrics = compute_metrics(preds, gts, probs)
    return avg_losses, metrics


# ====================== Main ======================
def main(args):
    import random, os
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); os.environ['PYTHONHASHSEED'] = str(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.use_gmm and not GMM_AVAILABLE:
        print("ERROR: GMM module not available!")
        sys.exit(1)


    clip_enc = CLIPImageEncoder(args.clip_model, freeze=args.freeze_clip).to(device)
    csg_enc = CSGEncoder(dim_x=clip_enc.dim_out, dim_s=args.dim_s, dim_v=args.dim_v).to(device)
    csg_dec = CSGDecoder(dim_s=args.dim_s, dim_v=args.dim_v, dim_x=224).to(device)

    clf = RealFakeClassifier(dim_s=args.dim_s, dim_y=2).to(device)

    # GMM
    if args.use_gmm:
        gmm = ContentPrototypeDecoupler(dim_s=args.dim_s, K=args.gmm_K).to(device)
        print(f"[Init] GMM enabled")
    else:
        gmm = None

    models = (clip_enc, csg_enc, csg_dec, clf, gmm)

    train_loader = get_dataloader(
        args.data_root, 'train', args.batch_size, args.num_workers,
        return_pil=False, use_captions=True
    )
    val_loader = get_dataloader(
        args.data_root, 'val', args.batch_size, args.num_workers,
        shuffle=False, return_pil=False, use_captions=True
    )

    # Optimizer
    params = [
        {'params': p.parameters(), 'lr': args.lr}
        for p in [csg_enc, csg_dec, clf] if p is not None
    ]

    if not args.freeze_clip:
        params.insert(0, {'params': clip_enc.parameters(), 'lr': args.lr * 0.01})

    opt = optim.Adam(params, weight_decay=args.weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    print(f"[Init] Device={device}, GMM={args.use_gmm}, CLIP frozen={args.freeze_clip}")
    if args.use_gmm:
        print(f"[Init] warmup_epochs={args.warmup_epochs}")
    if not args.freeze_clip and args.w_clip > 0:
        print(f"[Init] CLIP contrastive loss enabled (weight={args.w_clip}, temp={args.clip_temperature})")

    best_f1, best_metrics, patience = 0.0, {}, 0
    os.makedirs(args.save_dir, exist_ok=True)


    log_file = open(os.path.join(args.save_dir, 'training_log.txt'), 'w')
    log_file.write(f"Training Log - GMM={args.use_gmm}, K={args.gmm_K if args.use_gmm else 'N/A'}\n")
    log_file.write(f"CLIP Trainable: {not args.freeze_clip}, CLIP Loss Weight: {args.w_clip}\n")
    log_file.write("=" * 80 + "\n\n")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_met, gmm_stats = train_epoch(models, train_loader, opt, device, epoch, args)
        val_loss, val_met = validate(models, val_loader, device, args)
        sch.step()

        print(f"[{epoch:02d}/{args.epochs}] "
              f"Train {tr_loss['total']:.3f} (clip={tr_loss['clip']:.3f}) | "
              f"Val {val_loss['total']:.3f} | "
              f"F1 {val_met['f1']:.3f} | Acc {val_met['accuracy']:.3f}")

    
        log_file.write(f"Epoch {epoch:02d}/{args.epochs}\n")
        log_file.write(
            f"  Train Loss: {tr_loss['total']:.4f} "
            f"(cls={tr_loss['cls']:.4f}, recon={tr_loss['recon']:.4f}, "
            f"kl={tr_loss['kl']:.4f}, clip={tr_loss['clip']:.4f})\n"
        )
        log_file.write(f"  Val Loss:   {val_loss['total']:.4f}\n")
        log_file.write(
            f"  Val Metrics: F1={val_met['f1']:.4f}, Acc={val_met['accuracy']:.4f}, "
            f"AP={val_met['ap']:.4f}\n"
        )

        if args.use_gmm:
            log_file.write(
                f"  GMM: consistency={tr_loss['gmm_consistency']:.4f}, "
                f"nll={tr_loss['gmm_nll']:.4f}, recon={tr_loss['gmm_recon']:.4f}\n"
            )
            if 's_raw_mean' in gmm_stats:
                log_file.write(
                    f"  GMM s_raw: mean={gmm_stats['s_raw_mean']:.4f}, "
                    f"std={gmm_stats['s_raw_std']:.4f}\n"
                )
            if 's_tilde_mean' in gmm_stats:
                log_file.write(
                    f"  GMM s_tilde: mean={gmm_stats['s_tilde_mean']:.4f}, "
                    f"std={gmm_stats['s_tilde_std']:.4f}\n"
                )
            if 'residual_mean' in gmm_stats:
                log_file.write(
                    f"  GMM residual: mean={gmm_stats['residual_mean']:.4f}, "
                    f"std={gmm_stats['residual_std']:.4f}\n"
                )
            if 'gamma_mean' in gmm_stats:
                log_file.write(f"  GMM gamma_mean: {gmm_stats['gamma_mean']}\n")

        log_file.write("\n")
        log_file.flush()


        if val_met['f1'] > best_f1:
            best_f1, best_metrics, patience = val_met['f1'], val_met, 0
            ckpt = dict(
                epoch=epoch,
                csg_encoder=csg_enc.state_dict(),
                csg_decoder=csg_dec.state_dict(),
                classifier=clf.state_dict(),
                optimizer=opt.state_dict(),
                val_metrics=val_met,
                val_losses=val_loss,
                args=vars(args),
            )

            if args.use_gmm:
                if gmm is not None:
                    ckpt['gmm'] = gmm.state_dict()

            if not args.freeze_clip:
                ckpt['clip'] = clip_enc.state_dict()

            torch.save(ckpt, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"[SAVE] Best model updated (F1={best_f1:.3f})")
            log_file.write(f"  >>> Best model saved! F1={best_f1:.3f}\n")
        else:
            patience += 1
            if patience >= args.patience:
                print(f"[EARLY STOP] at epoch {epoch}, best F1={best_f1:.3f}")
                log_file.write(f"[EARLY STOP] at epoch {epoch}, best F1={best_f1:.3f}\n")
                break

    
    log_file.write("\n" + "=" * 80 + "\n")
    log_file.write("Final Best Results:\n")
    for k, v in best_metrics.items():
        log_file.write(f"  {k:12s}: {v:.4f}\n")
    log_file.close()

    print("\n[Final Results]")
    for k, v in best_metrics.items():
        print(f"{k:12s}: {v:.4f}")


# ====================== CLI ======================
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./data/cifake_split_v2_multi_classes')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--clip_model', type=str, default='openai/clip-vit-large-patch14')
    parser.add_argument('--dim_s', type=int, default=128)
    parser.add_argument('--dim_v', type=int, default=256)
    parser.add_argument('--freeze_clip', action='store_true')
    parser.add_argument('--use_gmm', action='store_true')
    parser.add_argument('--gmm_K', type=int, default=5)
    parser.add_argument('--warmup_epochs', type=int, default=0,
                        help='Epochs to warm up before applying GMM')

    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--lr_step', type=int, default=20)
    parser.add_argument('--lr_gamma', type=float, default=0.5)

    parser.add_argument('--w_cls', type=float, default=5.0)
    parser.add_argument('--w_recon', type=float, default=0.1)
    parser.add_argument('--w_kl', type=float, default=0.0005)
    parser.add_argument('--w_align', type=float, default=0.5)
    parser.add_argument('--w_csg', type=float, default=0.0)

    parser.add_argument('--w_clip', type=float, default=0.01,
                        help='Weight for CLIP contrastive loss (only when CLIP is trainable)')
    parser.add_argument('--clip_temperature', type=float, default=0.07,
                        help='Temperature for CLIP contrastive loss')

    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--patience', type=int, default=3)

    args = parser.parse_args()
    main(args)