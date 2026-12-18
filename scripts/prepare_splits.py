import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description='Lock anti-leakage train/val/test splits and V-A normalization params')
    p.add_argument('--features_dir', type=str, default='/home/lxm/Vid2VA/features')
    p.add_argument('--labels_file', type=str, default='', help='Real labels CSV (video_id,valence,arousal[,group_id]) or JSON')
    p.add_argument('--mock_labels', action='store_true', help='Generate mock V-A labels in [-1, 1]^2 for pipeline testing')
    p.add_argument('--out_dir', type=str, default='/home/lxm/Vid2VA/data_meta')
    p.add_argument('--train_ratio', type=float, default=0.8)
    p.add_argument('--val_ratio', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--label_range', type=str, default='-1,1', help='Theoretical min,max for both V and A (e.g. -1,1 or 0,1 or 1,9). Ignored if --fit_on_train.')
    p.add_argument('--fit_on_train', action='store_true', help='Compute min/max strictly from train split only (anti-leakage)')
    return p.parse_args()


def load_real_labels(path: Path) -> tuple[dict[str, dict], dict[str, str]]:
    labels, groups = {}, {}
    if path.suffix.lower() == '.json':
        raw = json.loads(path.read_text())
        if isinstance(raw, dict):
            for vid, info in raw.items():
                labels[str(vid)] = {'valence': float(info['valence']), 'arousal': float(info['arousal'])}
                if 'group_id' in info:
                    groups[str(vid)] = str(info['group_id'])
        elif isinstance(raw, list):
            for row in raw:
                vid = str(row['video_id'])
                labels[vid] = {'valence': float(row['valence']), 'arousal': float(row['arousal'])}
                if 'group_id' in row and row['group_id']:
                    groups[vid] = str(row['group_id'])
    else:
        with path.open('r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                vid = str(row['video_id']).removesuffix('.mp4')
                labels[vid] = {'valence': float(row['valence']), 'arousal': float(row['arousal'])}
                if row.get('group_id'):
                    groups[vid] = str(row['group_id'])
    return labels, groups


def make_group_split(ids: list[str], groups: dict[str, str], train_ratio: float, val_ratio: float, seed: int):
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for vid in ids:
        g = groups.get(vid, vid)
        grouped[g].append(vid)

    group_keys = sorted(grouped.keys())
    rng.shuffle(group_keys)

    n_total = len(ids)
    n_train_target = max(1, int(round(n_total * train_ratio)))
    n_val_target = max(1, int(round(n_total * val_ratio)))

    train_ids, val_ids, test_ids = [], [], []
    for g in group_keys:
        vids = sorted(grouped[g])
        if len(train_ids) < n_train_target:
            train_ids.extend(vids)
        elif len(val_ids) < n_val_target:
            val_ids.extend(vids)
        else:
            test_ids.extend(vids)

    # Ensure non-empty val/test for tiny datasets
    if not test_ids and len(train_ids) > 2:
        test_ids.append(train_ids.pop())
    if not val_ids and len(train_ids) > 1:
        val_ids.append(train_ids.pop())

    return sorted(train_ids), sorted(val_ids), sorted(test_ids)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_ids = sorted(p.stem for p in Path(args.features_dir).glob('*.pt'))
    if not feat_ids:
        raise RuntimeError(f'No .pt features found in {args.features_dir}. Run extract_features.py first.')

    if args.mock_labels:
        rng = random.Random(args.seed)
        labels = {}
        for vid in feat_ids:
            # Uniform across [-0.95, 0.95]^2 covering all 4 Russell quadrants
            labels[vid] = {
                'valence': round(rng.uniform(-0.95, 0.95), 4),
                'arousal': round(rng.uniform(-0.95, 0.95), 4),
            }
        groups = {}
        labels_out = out_dir / 'labels_mock.json'
        labels_out.write_text(json.dumps(labels, indent=2))
        print(f'[MOCK] Generated {len(labels)} mock V-A labels -> {labels_out}')
    else:
        if not args.labels_file:
            raise ValueError('Provide --labels_file or pass --mock_labels')
        labels, groups = load_real_labels(Path(args.labels_file))
        labels_out = out_dir / 'labels_aligned.json'
        labels_out.write_text(json.dumps(labels, indent=2))

    valid_ids = [vid for vid in feat_ids if vid in labels]
    if not valid_ids:
        raise RuntimeError('Zero overlap between extracted feature IDs and labels.')

    train_ids, val_ids, test_ids = make_group_split(
        valid_ids, groups, args.train_ratio, args.val_ratio, args.seed
    )
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    splits = {'train': train_ids, 'val': val_ids, 'test': test_ids, 'seed': args.seed}
    splits_path = out_dir / 'splits.json'
    splits_path.write_text(json.dumps(splits, indent=2))

    if args.fit_on_train:
        train_v = [labels[vid]['valence'] for vid in train_ids]
        train_a = [labels[vid]['arousal'] for vid in train_ids]
        norm_params = {
            'v_min': float(min(train_v)),
            'v_max': float(max(train_v)),
            'a_min': float(min(train_a)),
            'a_max': float(max(train_a)),
        }
    else:
        lo, hi = [float(x) for x in args.label_range.split(',')]
        norm_params = {'v_min': lo, 'v_max': hi, 'a_min': lo, 'a_max': hi}

    norm_path = out_dir / 'norm_params.json'
    norm_path.write_text(json.dumps(norm_params, indent=2))

    print(f'Locked splits -> {splits_path} (train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)})')
    print(f'Saved norm_params -> {norm_path}: {norm_params}')


if __name__ == '__main__':
    main()
