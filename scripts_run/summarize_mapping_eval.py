import argparse
import csv
import os
from typing import Dict, List, Optional, Tuple


STAGE_FILES = {
    "after_refine": ("mapping_metrics_after_refine.csv", "mapping_metrics.csv"),
    "before_refine": ("mapping_metrics_before_refine.csv",),
}


def read_metrics_csv(filepath: str) -> Optional[Tuple[float, float, float]]:
    try:
        with open(filepath, "r", newline="") as f:
            reader = csv.DictReader(f)
            row = next(reader, None)
            if row is None:
                return None
            return float(row["PSNR"]), float(row["SSIM"]), float(row["LPIPS"])
    except Exception as e:
        print(f"[WARN] Failed to parse {filepath}: {e}")
        return None


def find_stage_csv(scene_dir: str, stage: str) -> Optional[str]:
    for filename in STAGE_FILES[stage]:
        candidate = os.path.join(scene_dir, filename)
        if os.path.isfile(candidate):
            return candidate
    return None


def collect_dataset_metrics(dataset_dir: str, stage: str) -> List[Dict]:
    if not os.path.isdir(dataset_dir):
        return []

    scenes = sorted(
        d
        for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    )

    rows: List[Dict] = []
    for scene in scenes:
        csv_path = find_stage_csv(os.path.join(dataset_dir, scene), stage)
        if csv_path is None:
            continue
        parsed = read_metrics_csv(csv_path)
        if parsed is None:
            continue
        psnr_val, ssim_val, lpips_val = parsed
        rows.append(
            {
                "Sequence": scene,
                "PSNR": psnr_val,
                "SSIM": ssim_val,
                "LPIPS": lpips_val,
            }
        )
    return rows


def summarize_dataset(
    dataset_name: str,
    dataset_dir: str,
    stage: str,
    out_csv: Optional[str] = None,
) -> bool:
    rows = collect_dataset_metrics(dataset_dir, stage)
    if not rows:
        return False

    avg_psnr = sum(r["PSNR"] for r in rows) / len(rows)
    avg_ssim = sum(r["SSIM"] for r in rows) / len(rows)
    avg_lpips = sum(r["LPIPS"] for r in rows) / len(rows)

    if out_csv is None:
        parent_dir = os.path.dirname(os.path.abspath(dataset_dir))
        out_csv = os.path.join(parent_dir, f"{dataset_name}_mapping_eval_{stage}.csv")

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Sequence", "PSNR", "SSIM", "LPIPS"])
        for r in rows:
            writer.writerow(
                [r["Sequence"], f"{r['PSNR']:.4f}", f"{r['SSIM']:.4f}", f"{r['LPIPS']:.4f}"]
            )
        writer.writerow(
            ["Average", f"{avg_psnr:.4f}", f"{avg_ssim:.4f}", f"{avg_lpips:.4f}"]
        )

    seq_width = max(len("Sequence"), max(len(r["Sequence"]) for r in rows))
    print(f"\n=== {dataset_name} ({stage}, {len(rows)} sequences) ===")
    print(f"{'Sequence':<{seq_width}} | {'PSNR':>8} | {'SSIM':>8} | {'LPIPS':>8}")
    print(f"{'-' * seq_width}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 8}")
    for r in rows:
        print(
            f"{r['Sequence']:<{seq_width}} | {r['PSNR']:8.4f} | {r['SSIM']:8.4f} | {r['LPIPS']:8.4f}"
        )
    print(f"{'-' * seq_width}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 8}")
    print(f"{'Average':<{seq_width}} | {avg_psnr:8.4f} | {avg_ssim:8.4f} | {avg_lpips:8.4f}")
    print(f"Saved CSV: {out_csv}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Summarize WildGS-SLAM mapping evaluation metrics (PSNR, SSIM, LPIPS)."
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Path to a single dataset output directory (e.g., output/TUM_RGBD). "
        "If omitted, scans all dataset subdirectories under --output-root.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="./output",
        help="Root output directory containing per-dataset folders (default: ./output).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["after_refine", "before_refine", "both"],
        default="after_refine",
        help="Which refinement stage CSVs to summarize (default: after_refine).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output CSV path (only used when --dir is set and --stage is not 'both').",
    )
    args = parser.parse_args()

    stages = ["before_refine", "after_refine"] if args.stage == "both" else [args.stage]
    found_any = False

    if args.dir is not None:
        dataset_dir = args.dir.rstrip("/\\")
        if not os.path.isdir(dataset_dir):
            print(f"Directory does not exist: {dataset_dir}")
            return
        dataset_name = os.path.basename(os.path.abspath(dataset_dir))
        for stage in stages:
            out_csv = args.out if (args.out and len(stages) == 1) else None
            if summarize_dataset(dataset_name, dataset_dir, stage, out_csv=out_csv):
                found_any = True
    else:
        if not os.path.isdir(args.output_root):
            print(f"Output root directory does not exist: {args.output_root}")
            return
        datasets = sorted(
            d
            for d in os.listdir(args.output_root)
            if os.path.isdir(os.path.join(args.output_root, d))
        )
        for dataset in datasets:
            dataset_dir = os.path.join(args.output_root, dataset)
            for stage in stages:
                if summarize_dataset(dataset, dataset_dir, stage):
                    found_any = True

    if not found_any:
        print("No mapping_metrics CSV files found.")


if __name__ == "__main__":
    main()
