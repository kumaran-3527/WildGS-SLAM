import os
import glob
import argparse

def parse_fps_stats(base_dir):
    results = []
    
    # Map directory names to paper abbreviation names
    seq_abbr = {
        "freiburg2_desk_with_person": "fr2/dp",
        # "freiburg3_sitting_halfsphere": "fr3/shs",
        # "freiburg3_sitting_rpy": "fr3/sr",
        # "freiburg3_sitting_static": "fr3/ss",
        # "freiburg3_sitting_xyz": "fr3/sx",
        "freiburg3_walking_halfsphere": "fr3/whs",
        "freiburg3_walking_rpy": "fr3/wr",
        "freiburg3_walking_static": "fr3/ws",
        "freiburg3_walking_xyz": "fr3/wx"
    }

    subdirs = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    
    track_fps_list = []
    map_fps_list = []
    overall_fps_list = []
    track_vram_list = []
    map_vram_list = []
    overall_vram_list = []

    for seq in subdirs:
        filepath = os.path.join(base_dir, seq, "fps_stats.txt")
        abbr = seq_abbr.get(seq, seq)
        if os.path.exists(filepath):
            stats = {}
            with open(filepath, "r") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        try:
                            val_str = v.replace("MB", "").strip()
                            stats[k.strip()] = float(val_str)
                        except ValueError:
                            pass
            
            t_fps = stats.get("Tracking FPS", None)
            m_fps = stats.get("Mapping FPS", None)
            o_fps = stats.get("Overall FPS", None)
            t_vram = stats.get("Tracking Peak VRAM", None)
            m_vram = stats.get("Mapping Peak VRAM", None)
            o_vram = stats.get("Peak VRAM Usage", None)

            if t_fps is not None: track_fps_list.append(t_fps)
            if m_fps is not None: map_fps_list.append(m_fps)
            if o_fps is not None: overall_fps_list.append(o_fps)
            if t_vram is not None: track_vram_list.append(t_vram)
            if m_vram is not None: map_vram_list.append(m_vram)
            if o_vram is not None: overall_vram_list.append(o_vram)

            results.append({
                "sequence": seq,
                "abbr": abbr,
                "tracking_fps": f"{t_fps:.2f}" if t_fps is not None else "N/A",
                "mapping_fps": f"{m_fps:.2f}" if m_fps is not None else "N/A",
                "overall_fps": f"{o_fps:.2f}" if o_fps is not None else "N/A",
                "tracking_vram": f"{t_vram:.2f}" if t_vram is not None else "N/A",
                "mapping_vram": f"{m_vram:.2f}" if m_vram is not None else "N/A",
                "overall_vram": f"{o_vram:.2f}" if o_vram is not None else "N/A",
            })
        else:
            results.append({
                "sequence": seq,
                "abbr": abbr,
                "tracking_fps": "N/A",
                "mapping_fps": "N/A",
                "overall_fps": "N/A",
                "tracking_vram": "N/A",
                "mapping_vram": "N/A",
                "overall_vram": "N/A",
            })

    print("\n### Markdown Table\n")
    print("| Sequence | Abbr | Tracking FPS | Mapping FPS | Overall FPS | Tracking VRAM | Mapping VRAM | Overall VRAM |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['sequence']} | {r['abbr']} | {r['tracking_fps']} | {r['mapping_fps']} | {r['overall_fps']} | {r['tracking_vram']} | {r['mapping_vram']} | {r['overall_vram']} |")
    
    avg_t = f"{sum(track_fps_list)/len(track_fps_list):.2f}" if track_fps_list else "N/A"
    avg_m = f"{sum(map_fps_list)/len(map_fps_list):.2f}" if map_fps_list else "N/A"
    avg_o = f"{sum(overall_fps_list)/len(overall_fps_list):.2f}" if overall_fps_list else "N/A"
    
    avg_tv = f"{sum(track_vram_list)/len(track_vram_list):.2f}" if track_vram_list else "N/A"
    avg_mv = f"{sum(map_vram_list)/len(map_vram_list):.2f}" if map_vram_list else "N/A"
    avg_ov = f"{sum(overall_vram_list)/len(overall_vram_list):.2f}" if overall_vram_list else "N/A"
    
    print(f"| **Average** | **Avg** | **{avg_t}** | **{avg_m}** | **{avg_o}** | **{avg_tv}** | **{avg_mv}** | **{avg_ov}** |")

    # Print LaTeX Table format (suitable for paper)
    print("\n### LaTeX Table\n")
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Runtime Performance (FPS) on TUM RGB-D Dynamic Sequences.}")
    print("\\label{tab:runtime_fps}")
    print("\\begin{tabular}{l" + "c"*len(results) + "c}")
    print("\\toprule")
    
    header_abbrs = " & ".join([r['abbr'] for r in results]) + " & \\textbf{Avg}"
    print(f"Metric & {header_abbrs} \\\\")
    print("\\midrule")
    
    t_row = " & ".join([r['tracking_fps'] for r in results]) + f" & \\textbf{{{avg_t}}}"
    m_row = " & ".join([r['mapping_fps'] for r in results]) + f" & \\textbf{{{avg_m}}}"
    o_row = " & ".join([r['overall_fps'] for r in results]) + f" & \\textbf{{{avg_o}}}"
    
    tv_row = " & ".join([r['tracking_vram'] for r in results]) + f" & \\textbf{{{avg_tv}}}"
    mv_row = " & ".join([r['mapping_vram'] for r in results]) + f" & \\textbf{{{avg_mv}}}"
    ov_row = " & ".join([r['overall_vram'] for r in results]) + f" & \\textbf{{{avg_ov}}}"
    
    print(f"Tracking FPS & {t_row} \\\\")
    print(f"Mapping FPS & {m_row} \\\\")
    print(f"Overall FPS & {o_row} \\\\")
    print("\\midrule")
    print(f"Tracking Peak VRAM (MB) & {tv_row} \\\\")
    print(f"Mapping Peak VRAM (MB) & {mv_row} \\\\")
    print(f"Overall Peak VRAM (MB) & {ov_row} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default="output/TUM_RGBD", help="Path to output dataset directory")
    args = parser.parse_args()
    parse_fps_stats(args.dir)
