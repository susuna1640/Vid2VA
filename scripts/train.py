import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vid2va import (
    FeatureVADataset,
    VALoss,
    VANormalizer,
    Vid2VA,
    collate_va_batch,
    compute_va_metrics,
    va_to_quadrant,
)

QUADRANT_NAMES = ["Q1_Happy", "Q2_Tense", "Q3_Sad", "Q4_Calm"]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Stage 2 & 3: Train and evaluate Vid2VA")
    p.add_argument("--features_dir", type=str, default="/home/lxm/Vid2VA/features")
    p.add_argument("--labels_file", type=str, default="/home/lxm/Vid2VA/data_meta/labels_mock.json")
    p.add_argument("--splits_file", type=str, default="/home/lxm/Vid2VA/data_meta/splits.json")
    p.add_argument("--norm_params_file", type=str, default="/home/lxm/Vid2VA/data_meta/norm_params.json")
    p.add_argument("--save_dir", type=str, default="/home/lxm/Vid2VA/runs/vid2va_default")

    # Feature & architecture
    p.add_argument("--feat_type", type=str, default="backbone_mean", choices=["backbone_mean", "clip_proj", "concat"])
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dim_feedforward", type=int, default=512)
    p.add_argument("--input_dropout", type=float, default=0.3)
    p.add_argument("--transformer_dropout", type=float, default=0.2)
    p.add_argument("--head_hidden_dim", type=int, default=128)
    p.add_argument("--head_dropout", type=float, default=0.2)
    p.add_argument("--max_segments", type=int, default=32)

    # Optimization
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--mse_weight", type=float, default=1.0)
    p.add_argument("--ccc_weight", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--select_metric", type=str, default="mean_ccc", choices=["mean_ccc", "val_loss"])
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def evaluate(model: Vid2VA, loader: DataLoader, criterion: VALoss, device: torch.device):
    model.eval()
    v_trues, a_trues, v_preds, a_preds = [], [], [], []
    video_ids, attn_v_all, attn_a_all, lengths_all = [], [], [], []
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        feats = batch["features"].to(device)
        mask = batch["padding_mask"].to(device)
        v_true = batch["valence"].to(device)
        a_true = batch["arousal"].to(device)

        out = model(feats, padding_mask=mask)
        loss, _ = criterion(out["valence"], out["arousal"], v_true, a_true)
        total_loss += loss.item()
        n_batches += 1

        v_trues.append(v_true.cpu().numpy())
        a_trues.append(a_true.cpu().numpy())
        v_preds.append(out["valence"].cpu().numpy())
        a_preds.append(out["arousal"].cpu().numpy())
        video_ids.extend(batch["video_ids"])
        lengths_all.extend(batch["lengths"].tolist())
        attn_v_all.extend(out["attn_v"].cpu().tolist())
        attn_a_all.extend(out["attn_a"].cpu().tolist())

    v_true_np = np.concatenate(v_trues, axis=0)
    a_true_np = np.concatenate(a_trues, axis=0)
    v_pred_np = np.concatenate(v_preds, axis=0)
    a_pred_np = np.concatenate(a_preds, axis=0)

    metrics = compute_va_metrics(v_true_np, a_true_np, v_pred_np, a_pred_np)
    metrics["loss"] = total_loss / max(n_batches, 1)

    details = {
        "video_ids": video_ids,
        "lengths": lengths_all,
        "v_true": v_true_np,
        "a_true": a_true_np,
        "v_pred": v_pred_np,
        "a_pred": a_pred_np,
        "attn_v": [a[:L] for a, L in zip(attn_v_all, lengths_all)],
        "attn_a": [a[:L] for a, L in zip(attn_a_all, lengths_all)],
    }
    return metrics, details


def main():
    args = parse_args()
    seed_everything(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    splits = json.loads(Path(args.splits_file).read_text())
    labels = json.loads(Path(args.labels_file).read_text())
    normalizer = VANormalizer.from_json(args.norm_params_file)

    train_ds = FeatureVADataset(
        splits["train"], labels, args.features_dir, normalizer,
        feat_type=args.feat_type, max_segments=args.max_segments,
    )
    val_ds = FeatureVADataset(
        splits["val"], labels, args.features_dir, normalizer,
        feat_type=args.feat_type, max_segments=args.max_segments,
    )
    test_ds = FeatureVADataset(
        splits["test"], labels, args.features_dir, normalizer,
        feat_type=args.feat_type, max_segments=args.max_segments,
    )

    input_dim = train_ds[0]["features"].shape[-1]
    print(
        f"Dataset ready | train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} "
        f"| feat_type={args.feat_type} (dim={input_dim})"
    )

    drop_last = len(train_ds) >= args.batch_size * 2
    train_loader = DataLoader(
        train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_va_batch, drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_va_batch,
    )
    test_loader = DataLoader(
        test_ds, batch_size=min(args.batch_size, len(test_ds)), shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_va_batch,
    )

    model_cfg = {
        "input_dim": input_dim,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward,
        "input_dropout": args.input_dropout,
        "transformer_dropout": args.transformer_dropout,
        "head_hidden_dim": args.head_hidden_dim,
        "head_dropout": args.head_dropout,
        "max_segments": args.max_segments,
    }
    model = Vid2VA(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Vid2VA initialized ({n_params:,} trainable params) on {device}")

    criterion = VALoss(mse_weight=args.mse_weight, ccc_weight=args.ccc_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_score = -float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    best_ckpt = save_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            feats = batch["features"].to(device)
            mask = batch["padding_mask"].to(device)
            v_true = batch["valence"].to(device)
            a_true = batch["arousal"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(feats, padding_mask=mask)
            loss, _ = criterion(out["valence"], out["arousal"], v_true, a_true)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()
        train_loss = float(np.mean(train_losses))
        val_metrics, _ = evaluate(model, val_loader, criterion, device)

        score = val_metrics["mean_ccc"] if args.select_metric == "mean_ccc" else -val_metrics["loss"]
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "model_config": model_cfg,
                "feat_type": args.feat_type,
                "norm_params": normalizer.to_dict(),
                "val_metrics": val_metrics,
                "args": vars(args),
            }, best_ckpt)
        else:
            bad_epochs += 1

        history.append({"epoch": epoch, "train_loss": train_loss, "val": val_metrics})
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"tr_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_MAE(V/A)={val_metrics['v_mae']:.4f}/{val_metrics['a_mae']:.4f} | "
            f"val_CCC(V/A)={val_metrics['v_ccc']:.4f}/{val_metrics['a_ccc']:.4f} | "
            f"val_4Q={val_metrics['acc_4q'] * 100:.1f}%"
            + (" *" if improved else "")
        )

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch={best_epoch})")
            break

    (save_dir / "history.json").write_text(json.dumps(history, indent=2))

    # Strict final test evaluation using best validation checkpoint
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics, test_details = evaluate(model, test_loader, criterion, device)

    v_true_orig, a_true_orig, v_pred_orig, a_pred_orig = [], [], [], []
    for vt, at, vp, ap in zip(
        test_details["v_true"], test_details["a_true"], test_details["v_pred"], test_details["a_pred"]
    ):
        vto, ato = normalizer.denormalize(vt, at)
        vpo, apo = normalizer.denormalize(vp, ap)
        v_true_orig.append(vto)
        a_true_orig.append(ato)
        v_pred_orig.append(vpo)
        a_pred_orig.append(apo)

    report = {
        "best_epoch": best_epoch,
        "norm_params": normalizer.to_dict(),
        "test_norm_scale": test_metrics,
        "test_orig_scale": compute_va_metrics(
            np.array(v_true_orig), np.array(a_true_orig),
            np.array(v_pred_orig), np.array(a_pred_orig),
            quadrant_threshold=0.5 * (normalizer.v_min + normalizer.v_max),
        ),
    }
    (save_dir / "test_metrics.json").write_text(json.dumps(report, indent=2))

    q_pred = va_to_quadrant(test_details["v_pred"], test_details["a_pred"])
    preds_export = {}
    for i, vid in enumerate(test_details["video_ids"]):
        vn, an = float(test_details["v_pred"][i]), float(test_details["a_pred"][i])
        vo, ao = normalizer.denormalize(vn, an)
        vto, ato = normalizer.denormalize(float(test_details["v_true"][i]), float(test_details["a_true"][i]))
        preds_export[vid] = {
            "valence_norm": round(vn, 6),
            "arousal_norm": round(an, 6),
            "valence": round(vo, 6),
            "arousal": round(ao, 6),
            "gt_valence_norm": round(float(test_details["v_true"][i]), 6),
            "gt_arousal_norm": round(float(test_details["a_true"][i]), 6),
            "gt_valence": round(vto, 6),
            "gt_arousal": round(ato, 6),
            "pred_quadrant": QUADRANT_NAMES[int(q_pred[i])],
            "attn_v": [round(x, 4) for x in test_details["attn_v"][i]],
            "attn_a": [round(x, 4) for x in test_details["attn_a"][i]],
        }
    pred_path = save_dir / "test_pred_va.json"
    pred_path.write_text(json.dumps(preds_export, indent=2))

    print("\n=== FINAL TEST RESULTS (normalized [-1, 1] scale) ===")
    print(f"V-MAE: {test_metrics['v_mae']:.4f} | A-MAE: {test_metrics['a_mae']:.4f}")
    print(f"V-RMSE: {test_metrics['v_rmse']:.4f} | A-RMSE: {test_metrics['a_rmse']:.4f}")
    print(f"V-r: {test_metrics['v_pearson_r']:.4f} | A-r: {test_metrics['a_pearson_r']:.4f}")
    print(f"V-CCC: {test_metrics['v_ccc']:.4f} | A-CCC: {test_metrics['a_ccc']:.4f}")
    print(f"4Q-Acc: {test_metrics['acc_4q'] * 100:.2f}%")
    print(f"Confusion Matrix (Q1..Q4): {test_metrics['confusion_matrix_4q']}")
    print(f"Saved checkpoint: {best_ckpt}")
    print(f"Saved test predictions: {pred_path}")


if __name__ == "__main__":
    main()
