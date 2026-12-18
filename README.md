# Vid2VA (InternVideo-Next + Dual-Query Attentive Pooling)

Lightweight silent-video Valence–Arousal predictor aligned to `Music2Emotion`'s continuous `[-1, 1]^2` space.

## Architecture
- **Frozen video encoder**: `InternVideo-Next` (`internvideo_next_large_p14_res224_f16`), fixed 5s windows × 16 frames (224×224), saving both `backbone_mean` (`[T, 1024]`) and `clip_proj` (`[T, 768]`).
- **Temporal head (`Vid2VA`)**: `Linear(d_v -> 256) + LN + GELU + Dropout(0.3)` + learnable PosEmb -> `2-layer TransformerEncoder` (with `padding_mask`) -> **Dual-Query Attentive Pooling** (`h_v`, `h_a`) -> decoupled 2-layer V/A MLPs + `tanh`.
- **Loss**: `MSE(v) + MSE(a) + (1 - CCC(v)) + (1 - CCC(a))`.

## Quick Start (in `internvideo` conda env)

```bash
conda activate internvideo
cd /home/lxm/Vid2VA

# 1. Extract offline features (resumable with --skip_existing)
CUDA_VISIBLE_DEVICES=0 python scripts/extract_features.py \
  --video_dir /home/lxm/Vid2VA/videos \
  --output_dir /home/lxm/Vid2VA/features

# 2a. Lock splits & normalization with REAL Music2Emotion labels (CSV or JSON)
# CSV columns: video_id,valence,arousal[,group_id]
python scripts/prepare_splits.py \
  --features_dir /home/lxm/Vid2VA/features \
  --labels_file /path/to/music2emotion_labels.csv \
  --out_dir /home/lxm/Vid2VA/data_meta \
  --label_range -1,1   # or pass --fit_on_train for train-only min/max

# 2b. Or generate mock labels for pipeline smoke testing
python scripts/prepare_splits.py \
  --features_dir /home/lxm/Vid2VA/features \
  --mock_labels \
  --out_dir /home/lxm/Vid2VA/data_meta

# 3. Train & evaluate (exports best_model.pt, test_metrics.json, test_pred_va.json)
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --features_dir /home/lxm/Vid2VA/features \
  --labels_file /home/lxm/Vid2VA/data_meta/labels_aligned.json \
  --splits_file /home/lxm/Vid2VA/data_meta/splits.json \
  --norm_params_file /home/lxm/Vid2VA/data_meta/norm_params.json \
  --feat_type backbone_mean \
  --batch_size 64 --epochs 50 \
  --save_dir /home/lxm/Vid2VA/runs/exp_backbone_mean

# 4. Predict V-A on single video or external silent video folder (e.g. 623 generated videos)
CUDA_VISIBLE_DEVICES=0 python scripts/infer.py \
  --input /path/to/silent_videos_or_single.mp4 \
  --checkpoint /home/lxm/Vid2VA/runs/exp_backbone_mean/best_model.pt \
  --output /home/lxm/Vid2VA/outputs/generated_pred_va.json
```
