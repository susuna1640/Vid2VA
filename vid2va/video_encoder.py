from pathlib import Path
import numpy as np
import torch
import decord
from transformers import AutoConfig, AutoModel, VideoMAEImageProcessor


def build_segment_windows(
    duration: float,
    segment_sec: float = 5.0,
    min_tail_sec: float = 1.5,
    max_segments: int = 12,
) -> list[tuple[float, float]]:
    """Fixed-width 5s windows to preserve physical motion speed (Arousal).
    For a remaining tail >= min_tail_sec, takes the final [duration - segment_sec, duration]
    window so frame spacing stays constant instead of stretching a short tail.
    """
    if duration <= segment_sec:
        return [(0.0, max(duration, 1e-3))]

    windows = []
    start = 0.0
    while start + segment_sec <= duration + 1e-6 and len(windows) < max_segments:
        windows.append((start, start + segment_sec))
        start += segment_sec

    tail = duration - start
    if tail >= min_tail_sec and len(windows) < max_segments:
        windows.append((max(0.0, duration - segment_sec), duration))
    return windows


def decode_video_segments(
    video_path: str | Path,
    segment_sec: float = 5.0,
    num_frames: int = 16,
    min_tail_sec: float = 1.5,
    max_segments: int = 12,
) -> tuple[list[list[np.ndarray]], float, float]:
    """Decode silent video frames only (never touches audio stream)."""
    vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
    total_frames = len(vr)
    fps = float(vr.get_avg_fps())
    if total_frames <= 0 or fps <= 0:
        raise ValueError(f'Invalid video stream: {video_path} (frames={total_frames}, fps={fps})')

    duration = total_frames / fps
    windows = build_segment_windows(
        duration=duration,
        segment_sec=segment_sec,
        min_tail_sec=min_tail_sec,
        max_segments=max_segments,
    )

    all_indices = []
    for t_start, t_end in windows:
        f_start = int(round(t_start * fps))
        f_end = int(round(t_end * fps)) - 1
        f_start = max(0, min(f_start, total_frames - 1))
        f_end = max(f_start, min(f_end, total_frames - 1))
        seg_idx = np.linspace(f_start, f_end, num_frames).round().astype(np.int64)
        all_indices.append(seg_idx)

    flat_indices = np.concatenate(all_indices, axis=0)
    frames_np = vr.get_batch(flat_indices).asnumpy()  # [N_seg * num_frames, H, W, 3] RGB uint8

    clips = []
    for i in range(len(windows)):
        clip = frames_np[i * num_frames : (i + 1) * num_frames]
        clips.append([clip[j] for j in range(num_frames)])
    return clips, duration, fps


class InternVideoNextExtractor:
    """Frozen InternVideo-Next spatiotemporal encoder producing both backbone_mean and clip_proj."""

    def __init__(
        self,
        model_dir: str = '/home/lxm/Vid2VA/internvideo_next_large_p14_res224_f16',
        device: str = 'cuda',
        batch_clips: int = 8,
    ):
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.batch_clips = batch_clips

        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        self.processor = VideoMAEImageProcessor.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(
            model_dir, config=config, trust_remote_code=True
        ).to(self.device).half().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _forward_both(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single backbone pass -> (backbone_mean [B, 1024], clip_proj [B, 768])."""
        bb = self.model.model
        x = bb.patch_embed(pixel_values.type(bb.dtype))
        B, T, L, C = x.shape
        x = x.view(B, T * L, C)

        cls_tokens = bb.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        if bb.sep_pos_embed:
            pos_embed = bb.pos_embed_spatial.repeat(1, bb.grid_size[0], 1) + torch.repeat_interleave(
                bb.pos_embed_temporal, bb.grid_size[1] * bb.grid_size[2], dim=1
            )
            pos_embed = torch.cat([bb.pos_embed_cls.expand(pos_embed.shape[0], -1, -1), pos_embed], dim=1)
        else:
            pos_embed = bb.pos_embed

        if bb.pos_embed[0].shape != x[0].shape:
            pos_embed = bb.expand_pos_embed(bb.pos_embed, T, L)
        x = x + pos_embed

        residual = None
        for blk in bb.blocks:
            if isinstance(x, tuple) and len(x) == 2:
                x, residual = x
            x = blk(x, residual=residual)
        if isinstance(x, tuple) and len(x) == 2:
            x, residual = x
            if residual is not None:
                x = x + residual

        backbone_mean = x[:, bb.cls_token_num:, :].mean(dim=1)  # [B, 1024]
        clip_proj = bb.clip_projector(x)                         # [B, 768]
        return backbone_mean, clip_proj

    @torch.no_grad()
    def extract_video(
        self,
        video_path: str | Path,
        segment_sec: float = 5.0,
        num_frames: int = 16,
        min_tail_sec: float = 1.5,
        max_segments: int = 12,
    ) -> dict:
        clips, duration, fps = decode_video_segments(
            video_path=video_path,
            segment_sec=segment_sec,
            num_frames=num_frames,
            min_tail_sec=min_tail_sec,
            max_segments=max_segments,
        )

        # Preprocess each clip -> [1, C, T, H, W]
        tensors = []
        for clip in clips:
            pv = self.processor(clip, return_tensors='pt')['pixel_values']  # [1, T, C, H, W]
            tensors.append(pv.permute(0, 2, 1, 3, 4))
        all_pv = torch.cat(tensors, dim=0)  # [N_seg, C, T, H, W]

        bm_list, cp_list = [], []
        for i in range(0, all_pv.shape[0], self.batch_clips):
            chunk = all_pv[i : i + self.batch_clips].to(self.device, dtype=torch.float16)
            bm, cp = self._forward_both(chunk)
            bm_list.append(bm.cpu())
            cp_list.append(cp.cpu())

        return {
            'video_id': Path(video_path).stem,
            'duration': float(duration),
            'fps': float(fps),
            'num_segments': int(all_pv.shape[0]),
            'backbone_mean': torch.cat(bm_list, dim=0).half(),  # [N_seg, 1024]
            'clip_proj': torch.cat(cp_list, dim=0).half(),      # [N_seg, 768]
        }
