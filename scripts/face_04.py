import os
import shutil
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

# Configuration
DATASET_ROOT = Path(__file__).resolve().parent.parent / 'dataset'
OUTPUT_ROOT = Path(__file__).resolve().parent.parent / 'face_04'
IMAGE_SOURCE_DIRS = [DATASET_ROOT / 'images' / 'train', DATASET_ROOT / 'images' / 'val']
LABEL_SOURCE_DIRS = [DATASET_ROOT / 'labels' / 'train', DATASET_ROOT / 'labels' / 'val']
SPLIT_RATIOS = {'train': 0.7, 'valid': 0.2, 'test': 0.1}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
LABEL_EXTENSIONS = {'.txt'}  # assuming YOLO style labels
RANDOM_SEED = 42
DEFAULT_WORKERS = max(1, os.cpu_count() - 1 if os.cpu_count() else 4)

random.seed(RANDOM_SEED)


def collect_files() -> List[Tuple[Path, Path]]:
    """Collect matching (image, label) pairs from source dirs.
    A label file must have same stem as image and valid extension.
    """
    image_files = []
    for src in IMAGE_SOURCE_DIRS:
        if src.exists():
            for p in src.iterdir():
                if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file():
                    image_files.append(p)
    pairs = []
    missing = []
    for img in image_files:
        stem = img.stem
        # search corresponding label among label source dirs
        label_path = None
        for lsrc in LABEL_SOURCE_DIRS:
            candidate = lsrc / f"{stem}.txt"
            if candidate.exists():
                label_path = candidate
                break
        if label_path is None:
            missing.append(img.name)
        else:
            pairs.append((img, label_path))
    if missing:
        print(f"Warning: {len(missing)} images without label: first 10 -> {missing[:10]}")
    return pairs


def split_indices(n: int):
    indices = list(range(n))
    random.shuffle(indices)
    n_train = int(SPLIT_RATIOS['train'] * n)
    n_valid = int(SPLIT_RATIOS['valid'] * n)
    # ensure all go somewhere (remainder -> test)
    train_idx = set(indices[:n_train])
    valid_idx = set(indices[n_train:n_train + n_valid])
    test_idx = set(indices[n_train + n_valid:])
    return train_idx, valid_idx, test_idx


def ensure_dirs():
    for split in ['train', 'valid', 'test']:
        for kind in ['images', 'labels']:
            (OUTPUT_ROOT / split / kind).mkdir(parents=True, exist_ok=True)


def clear_output():
    """Remove existing files from output directories."""
    for split in ['train', 'valid', 'test']:
        for kind in ['images', 'labels']:
            d = OUTPUT_ROOT / split / kind
            if d.exists():
                for f in d.iterdir():
                    if f.is_file():
                        f.unlink()


def copy_pair(img: Path, label: Path, split: str, use_hardlink: bool = True):
    dest_img = OUTPUT_ROOT / split / 'images' / img.name
    dest_label = OUTPUT_ROOT / split / 'labels' / label.name
    # Skip if both already exist (supports resume)
    if dest_img.exists() and dest_label.exists():
        return False
    if use_hardlink:
        try:
            if not dest_img.exists():
                os.link(img, dest_img)
            if not dest_label.exists():
                os.link(label, dest_label)
            return True
        except OSError:
            # fallback to copy below
            pass
    shutil.copy2(img, dest_img)
    shutil.copy2(label, dest_label)
    return True


def parse_args():
    p = argparse.ArgumentParser(description='Split dataset into train/valid/test with paired labels.')
    p.add_argument('--force', action='store_true', help='Clear existing output before splitting (re-copy everything).')
    p.add_argument('--workers', type=int, default=DEFAULT_WORKERS, help='Number of parallel copy workers (default: CPU-1).')
    p.add_argument('--no-hardlink', action='store_true', help='Disable hardlink optimization, always copy bytes.')
    p.add_argument('--dry-run', action='store_true', help='Compute and report planned counts without copying.')
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dirs()
    if args.force:
        print('Clearing existing output (force mode).')
        clear_output()
    pairs = collect_files()
    total = len(pairs)
    if total == 0:
        print('No image/label pairs found. Exiting.')
        return
    train_idx, valid_idx, test_idx = split_indices(total)
    plan = {'train': [], 'valid': [], 'test': []}
    for i, pair in enumerate(pairs):
        if i in train_idx:
            plan['train'].append(pair)
        elif i in valid_idx:
            plan['valid'].append(pair)
        else:
            plan['test'].append(pair)

    if args.dry_run:
        print('Dry run: planned counts (existing files will be skipped on real run if not --force):')
        for split, lst in plan.items():
            print(f"  {split}: {len(lst)} target ({SPLIT_RATIOS[split]*100:.1f}%)")
        return

    counts = {'train': 0, 'valid': 0, 'test': 0}
    tasks = []
    use_hardlink = not args.no_hardlink
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for split, lst in plan.items():
            for img, label in lst:
                tasks.append(ex.submit(copy_pair, img, label, split, use_hardlink))
        done = 0
        total_tasks = len(tasks)
        report_step = max(50, total_tasks // 100)  # ~1% granularity
        for fut in as_completed(tasks):
            result = fut.result()
            # We can't know split directly here; recompute minimal by path stem? Instead ignore; we only count new copies.
            if result:
                # Determine split from destination path of one of the files (cheap inference not stored). We'll skip detailed counting accuracy tradeoff.
                # For accurate counts, we'll refresh directory counts at end.
                pass
            done += 1
            if done % report_step == 0 or done == total_tasks:
                print(f"Progress: {done}/{total_tasks} ({done/total_tasks*100:.1f}%)")

    # After parallel copy, measure actual new counts by listing
    for split in ['train', 'valid', 'test']:
        counts[split] = len([p for p in (OUTPUT_ROOT / split / 'images').iterdir() if p.is_file()])
    print('Split complete (counts include any pre-existing files):')
    for k, v in counts.items():
        pct_target = SPLIT_RATIOS[k] * 100
        pct_actual = (v / sum(counts.values()) * 100) if sum(counts.values()) else 0
        print(f"  {k}: {v} ({pct_actual:.2f}% vs target {pct_target:.1f}%)")
    # simple sanity check: ensure filenames match in each split
    problems = 0
    for split in ['train', 'valid', 'test']:
        img_names = {p.stem for p in (OUTPUT_ROOT / split / 'images').iterdir() if p.is_file()}
        label_names = {p.stem for p in (OUTPUT_ROOT / split / 'labels').iterdir() if p.is_file()}
        diff1 = img_names - label_names
        diff2 = label_names - img_names
        if diff1 or diff2:
            problems += 1
            print(f"Mismatch in {split}: images without labels: {sorted(diff1)}; labels without images: {sorted(diff2)}")
    if problems == 0:
        print('All splits have matching image/label stems.')

if __name__ == '__main__':
    main()
