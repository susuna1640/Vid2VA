import argparse
import sys
import time
from pathlib import Path
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vid2va.video_encoder import InternVideoNextExtractor


def parse_args():
    p = argparse.ArgumentParser(description='Stage 1: Offline InternVideo-Next feature extraction')
    p.add_argument('--video_dir', type=str, default='/home/lxm/Vid2VA/videos')
    p.add_argument('--output_dir', type=str, default='/home/lxm/Vid2VA/features')
    p.add_argument('--model_dir', type=str, default='/home/lxm/Vid2VA/internvideo_next_large_p14_res224_f16')
    p.add_argument('--segment_sec', type=float, default=5.0)
    p.add_argument('--num_frames', type=int, default=16)
    p.add_argument('--min_tail_sec', type=float, default=1.5)
    p.add_argument('--max_segments', type=int, default=12)
    p.add_argument('--batch_clips', type=int, default=8)
    p.add_argument('--skip_existing', action='store_true', default=True)
    p.add_argument('--no_skip_existing', dest='skip_existing', action='store_false')
    p.add_argument('--limit', type=int, default=0, help='If >0, only process first N videos')
    p.add_argument('--device', type=str, default='cuda')
    return p.parse_args()


def main():
    args = parse_args()
    video_dir = Path(args.video_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {'.mp4', '.mkv', '.avi', '.mov', '.webm'}
    videos = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in exts)
    if args.limit > 0:
        videos = videos[:args.limit]
    print(f'Found {len(videos)} videos in {video_dir}')

    extractor = InternVideoNextExtractor(
        model_dir=args.model_dir,
        device=args.device,
        batch_clips=args.batch_clips,
    )

    t0 = time.time()
    ok, skipped, failed = 0, 0, []
    for vp in tqdm(videos, desc='Extracting InternVideo-Next'):
        out_path = out_dir / f'{vp.stem}.pt'
        if args.skip_existing and out_path.exists():
            skipped += 1
            continue
        try:
            blob = extractor.extract_video(
                vp,
                segment_sec=args.segment_sec,
                num_frames=args.num_frames,
                min_tail_sec=args.min_tail_sec,
                max_segments=args.max_segments,
            )
            tmp_path = out_path.with_suffix('.pt.tmp')
            torch.save(blob, tmp_path)
            tmp_path.replace(out_path)
            ok += 1
        except Exception as e:
            failed.append((vp.name, str(e)))
            print(f'[WARN] Failed on {vp.name}: {e}')

    elapsed = time.time() - t0
    print(f'Done in {elapsed:.1f}s | extracted={ok}, skipped={skipped}, failed={len(failed)}')
    if failed:
        fail_log = out_dir / 'failed_videos.txt'
        fail_log.write_text('\n'.join(f'{n}\t{err}' for n, err in failed) + '\n')
        print(f'Failed list written to {fail_log}')


if __name__ == '__main__':
    main()
