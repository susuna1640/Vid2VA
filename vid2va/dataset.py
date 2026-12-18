import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


class VANormalizer:
    """Linearly maps raw (v, a) <-> [-1, 1]^2 using saved min/max bounds."""

    def __init__(self, v_min: float, v_max: float, a_min: float, a_max: float):
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.a_min = float(a_min)
        self.a_max = float(a_max)

    def normalize(self, v: float, a: float) -> tuple[float, float]:
        vn = 2.0 * (v - self.v_min) / max(self.v_max - self.v_min, 1e-8) - 1.0
        an = 2.0 * (a - self.a_min) / max(self.a_max - self.a_min, 1e-8) - 1.0
        return max(-1.0, min(1.0, vn)), max(-1.0, min(1.0, an))

    def denormalize(self, vn: float, an: float) -> tuple[float, float]:
        v = 0.5 * (vn + 1.0) * (self.v_max - self.v_min) + self.v_min
        a = 0.5 * (an + 1.0) * (self.a_max - self.a_min) + self.a_min
        return float(v), float(a)

    def to_dict(self) -> dict:
        return {
            'v_min': self.v_min,
            'v_max': self.v_max,
            'a_min': self.a_min,
            'a_max': self.a_max,
        }

    @classmethod
    def from_json(cls, path: str | Path) -> 'VANormalizer':
        data = json.loads(Path(path).read_text())
        return cls(**data)


class FeatureVADataset(Dataset):
    """Loads offline segment features (.pt) and normalized V-A labels for a split."""

    def __init__(
        self,
        video_ids: list[str],
        labels: dict[str, dict],
        features_dir: str | Path,
        normalizer: VANormalizer,
        feat_type: str = 'backbone_mean',
        max_segments: int = 32,
    ):
        self.features_dir = Path(features_dir)
        self.normalizer = normalizer
        self.feat_type = feat_type
        self.max_segments = max_segments

        self.samples = []
        missing = 0
        for vid in video_ids:
            feat_path = self.features_dir / f'{vid}.pt'
            if feat_path.exists() and vid in labels:
                self.samples.append((vid, feat_path, labels[vid]))
            else:
                missing += 1
        if missing > 0:
            print(f'[FeatureVADataset] Skipped {missing} IDs without both feature .pt and label.')
        if not self.samples:
            raise RuntimeError(f'No valid samples found in {self.features_dir}')

    def __len__(self) -> int:
        return len(self.samples)

    def _load_feat(self, path: Path) -> torch.Tensor:
        blob = torch.load(path, map_location='cpu', weights_only=True)
        if self.feat_type == 'backbone_mean':
            feat = blob['backbone_mean']
        elif self.feat_type == 'clip_proj':
            feat = blob['clip_proj']
        elif self.feat_type == 'concat':
            feat = torch.cat([blob['backbone_mean'], blob['clip_proj']], dim=-1)
        else:
            raise ValueError(f'Unknown feat_type: {self.feat_type}')
        feat = feat.float()
        if feat.shape[0] > self.max_segments:
            feat = feat[:self.max_segments]
        return feat

    def __getitem__(self, idx: int) -> dict:
        vid, feat_path, lbl = self.samples[idx]
        feat = self._load_feat(feat_path)
        vn, an = self.normalizer.normalize(float(lbl['valence']), float(lbl['arousal']))
        return {
            'video_id': vid,
            'features': feat,
            'length': feat.shape[0],
            'valence': torch.tensor(vn, dtype=torch.float32),
            'arousal': torch.tensor(an, dtype=torch.float32),
        }


def collate_va_batch(batch: list[dict]) -> dict:
    max_len = max(item['length'] for item in batch)
    dim = batch[0]['features'].shape[-1]
    B = len(batch)

    padded = torch.zeros(B, max_len, dim, dtype=torch.float32)
    padding_mask = torch.ones(B, max_len, dtype=torch.bool)  # True = padded
    lengths = torch.zeros(B, dtype=torch.long)

    for i, item in enumerate(batch):
        L = item['length']
        padded[i, :L] = item['features']
        padding_mask[i, :L] = False
        lengths[i] = L

    return {
        'video_ids': [item['video_id'] for item in batch],
        'features': padded,
        'padding_mask': padding_mask,
        'lengths': lengths,
        'valence': torch.stack([item['valence'] for item in batch]),
        'arousal': torch.stack([item['arousal'] for item in batch]),
    }
