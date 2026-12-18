import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vid2va import VANormalizer, Vid2VA, va_to_quadrant
from vid2va.video_encoder import InternVideoNextExtractor

QUADRANT_NAMES = ["Q1_Happy", "Q2_Tense", "Q3_Sad", "Q4_Calm"]


def parse_args():
    p = argparse.ArgumentParser(description="Stage 4: Predict unified V-A for single video or directory of silent videos")
    p.add_argument("--input", type=str, required=True, help="Path to a single .mp4 or directory of videos")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained best_model.pt")
    p.add_argument("--output", type=str, default="/home/lxm/Vid2VA/outputs/pred_va.json")
    p.add_argument("--model_dir", type=str, default="/home/lxm/Vid2VA/internvideo_next_large_p14_res224_f16")
    p.add_argument("--segment_sec", type=float, default=5.0)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--min_tail_sec", type=float, default=1.5)
    p.add_argument("--max_segments", type=int, default=12)
    p.add_argument("--batch_clips", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    feat_type = ckpt["feat_type"]
    normalizer = VANormalizer(**ckpt["norm_params"])

    vid2va = Vid2VA(**ckpt["model_config"]).to(device).eval()
    vid2va.load_state_dict(ckpt["model_state_dict"])

    extractor = InternVideoNextExtractor(
        model_dir=args.model_dir,
        device=args.device,
        batch_clips=args.batch_clips,
    )

    in_path = Path(args.input)
    exts = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
    if in_path.is_file():
        videos = [in_path]
    else:
        videos = sorted(p for p in in_path.iterdir() if p.suffix.lower() in exts)
    if not videos:
        raise RuntimeError(f"No videos found at {in_path}")

    results = {}
    with torch.no_grad():
        for vp in tqdm(videos, desc="Inferring V-A"):
            blob = extractor.extract_video(
                vp,
                segment_sec=args.segment_sec,
                num_frames=args.num_frames,
                min_tail_sec=args.min_tail_sec,
                max_segments=args.max_segments,
            )
            if feat_type == "backbone_mean":
                feat = blob["backbone_mean"]
            elif feat_type == "clip_proj":
                feat = blob["clip_proj"]
            elif feat_type == "concat":
                feat = torch.cat([blob["backbone_mean"], blob["clip_proj"]], dim=-1)
            else:
                raise ValueError(f"Unknown feat_type: {feat_type}")

            feat = feat.float().unsqueeze(0).to(device)  # [1, T, D]
            mask = torch.zeros(1, feat.shape[1], dtype=torch.bool, device=device)
            out = vid2va(feat, padding_mask=mask)

            vn = float(out["valence"][0].item())
            an = float(out["arousal"][0].item())
            vo, ao = normalizer.denormalize(vn, an)
            q = int(va_to_quadrant(np.array([vn]), np.array([an]))[0])

            results[vp.stem] = {
                "video_path": str(vp),
                "duration": round(blob["duration"], 3),
                "num_segments": blob["num_segments"],
                "valence_norm": round(vn, 6),
                "arousal_norm": round(an, 6),
                "valence": round(vo, 6),
                "arousal": round(ao, 6),
                "pred_quadrant": QUADRANT_NAMES[q],
                "attn_v": [round(x, 4) for x in out["attn_v"][0].cpu().tolist()],
                "attn_a": [round(x, 4) for x in out["attn_a"][0].cpu().tolist()],
            }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved predictions for {len(results)} videos -> {out_path}")


if __name__ == "__main__":
    main()
