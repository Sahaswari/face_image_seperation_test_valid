import matplotlib.pyplot as plt
from pathlib import Path
import csv

OUTPUT_ROOT = Path(__file__).resolve().parent.parent / 'face_04'


def count_split(split: str):
    img_dir = OUTPUT_ROOT / split / 'images'
    label_dir = OUTPUT_ROOT / split / 'labels'
    img_count = len([p for p in img_dir.iterdir() if p.is_file()]) if img_dir.exists() else 0
    label_count = len([p for p in label_dir.iterdir() if p.is_file()]) if label_dir.exists() else 0
    return img_count, label_count


def main():
    splits = ['train', 'valid', 'test']
    img_counts = []
    label_counts = []
    for s in splits:
        ic, lc = count_split(s)
        img_counts.append(ic)
        label_counts.append(lc)
    # Basic consistency / counts output
    print('Split counts:')
    for s, ic, lc in zip(splits, img_counts, label_counts):
        status = 'OK' if ic == lc else 'MISMATCH'
        ratio = f"{(ic/lc):.3f}" if lc else 'inf'
        print(f"  {s:>5}: images={ic:6d} labels={lc:6d} ratio(img/label)={ratio} [{status}]")

    mismatches = [s for s, ic, lc in zip(splits, img_counts, label_counts) if ic != lc]
    if mismatches:
        print(f"Warning: mismatched counts in splits: {mismatches}")
    else:
        print('All splits have equal image and label counts.')

    total_imgs = sum(img_counts)
    total_labels = sum(label_counts)
    img_ratios = [c / total_imgs if total_imgs else 0 for c in img_counts]
    label_ratios = [c / total_labels if total_labels else 0 for c in label_counts]

    # Bar plot (grouped)
    fig, ax = plt.subplots(figsize=(7,4))
    x = range(len(splits))
    width = 0.38
    img_bars = ax.bar([xi - width/2 for xi in x], img_counts, width, label='Images', color='#4C72B0')
    lbl_bars = ax.bar([xi + width/2 for xi in x], label_counts, width, label='Labels', color='#DD8452')
    for bars, ratios in [(img_bars, img_ratios), (lbl_bars, label_ratios)]:
        for bar, ratio in zip(bars, ratios):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{int(bar.get_height())}\n{ratio*100:.1f}%", ha='center', va='bottom', fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(splits)
    ax.set_ylabel('Count')
    ax.set_title('Dataset Split Distribution (Images vs Labels)')
    ax.legend()
    plt.tight_layout()
    out_path = OUTPUT_ROOT / 'split_distribution.png'
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")

    # Save CSV summary
    csv_path = OUTPUT_ROOT / 'split_counts.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'images', 'labels', 'images_pct', 'labels_pct', 'images_to_labels_ratio'])
        for s, ic, lc, ip, lp in zip(splits, img_counts, label_counts, img_ratios, label_ratios):
            writer.writerow([s, ic, lc, f"{ip*100:.2f}", f"{lp*100:.2f}", f"{(ic/lc):.4f}" if lc else 'inf'])
    print(f"CSV summary saved to {csv_path}")

if __name__ == '__main__':
    main()
