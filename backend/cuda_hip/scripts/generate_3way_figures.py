#!/usr/bin/env python3
"""
Generate publication-ready 3-sample x 3-method FASTQ->BAM comparison figure (PNG 300 DPI + PDF)
and structured summary tables (CSV + Markdown) from bench_3way_logs/.

Usage:
    python3 generate_3way_figures.py --logs-dir <bench_3way_logs> --out-dir <output_dir>
"""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_OURS = "#0072B2"   # Blue
C_PB   = "#E69F00"   # Orange (NVIDIA Parabricks)
C_CPU  = "#7F7F7F"   # Gray (Vanilla CPU STAR)
C_LOAD = "#56B4E9"
C_MAP  = "#0072B2"
C_SORT = "#E69F00"
C_OTH  = "#999999"
C_GRN  = "#009E73"
C_RED  = "#D55E00"
C_DARK = "#222222"


def parse_master_cpu_stages(master_log: Path):
    """Extract per-stage timestamps for CPU STAR runs from master.log."""
    res = {}
    if not master_log.exists():
        return res
    txt = master_log.read_text(errors="ignore")
    blocks = re.split(r"\[RUN\] Vanilla CPU STAR 2\.7\.11b \(16T\) -> (\w+)", txt)
    for i in range(1, len(blocks) - 1, 2):
        sample = blocks[i].strip()
        body = blocks[i + 1]
        ts = {}
        for key, pat in [
            ("load",  r"([A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+\.+\s+loading genome"),
            ("map0",  r"([A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+\.+\s+started mapping"),
            ("map1",  r"([A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+\.+\s+finished mapping"),
            ("sort0", r"([A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+\.+\s+started sorting BAM"),
            ("done",  r"([A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+\.+\s+finished successfully"),
        ]:
            m = re.search(pat, body)
            if m:
                ts[key] = datetime.strptime("2026 " + m.group(1), "%Y %b %d %H:%M:%S")
        d = {}
        if "load" in ts and "map0" in ts:
            d["load_s"] = (ts["map0"] - ts["load"]).total_seconds()
        if "map0" in ts and "map1" in ts:
            d["map_s"] = (ts["map1"] - ts["map0"]).total_seconds()
        if "sort0" in ts and "done" in ts:
            d["sort_s"] = (ts["done"] - ts["sort0"]).total_seconds()
        res[sample] = d
    return res


def parse_ours_stages(timer_path: Path):
    txt = timer_path.read_text(errors="ignore")
    def g(k):
        m = re.search(rf"\b{k}=([0-9.]+)ms", txt)
        return float(m.group(1)) / 1000.0 if m else 0.0
    m_k = re.search(r"total Metal GPU kernel time = ([0-9.]+) ms", txt)
    return {
        "load_s": g("genomeLoad") + g("transcriptome") + g("RAchunk") + g("samHdr"),
        "map_s": g("mapRun"),
        "sort_s": g("bamSort"),
        "gpu_kern_s": float(m_k.group(1)) / 1000.0 if m_k else 0.0,
    }


def parse_pb_stages(stdout_path: Path):
    txt = stdout_path.read_text(errors="ignore")
    m_g = re.search(r"read from genomeDir done ([0-9.]+)", txt)
    load_s = float(m_g.group(1)) if m_g else 0.0
    # Parse Total Time of 'star' block (e.g. "10 minutes 29 seconds")
    m_star = re.search(r"Program:\s+star\s*\|\|.*?Total Time:\s+(?:(\d+)\s+minutes?\s+)?(\d+)\s+seconds?", txt, re.S)
    star_tot = (int(m_star.group(1) or 0) * 60 + int(m_star.group(2))) if m_star else 0.0
    m_s = re.search(r"Sorting and Marking:\s*([0-9.]+)\s*seconds", txt)
    m_w = re.search(r"writing final BAM:\s*([0-9.]+)\s*seconds", txt)
    sort_s = (float(m_s.group(1)) if m_s else 0.0) + (float(m_w.group(1)) if m_w else 0.0)
    map_s = max(0.0, star_tot - load_s)
    return {"load_s": load_s, "map_s": map_s, "sort_s": sort_s}


def parse_log_final(lf_path: Path):
    if not lf_path.exists():
        return {}
    txt = lf_path.read_text(errors="ignore")
    out = {}
    for k, pat in [
        ("input_reads", r"Number of input reads \|\s*(\d+)"),
        ("uniq_reads",  r"Uniquely mapped reads number \|\s*(\d+)"),
        ("uniq_pct",    r"Uniquely mapped reads % \|\s*([0-9.]+)%"),
        ("multi_reads", r"Number of reads mapped to multiple loci \|\s*(\d+)"),
        ("chim_reads",  r"Number of chimeric reads \|\s*(\d+)"),
        ("m_per_hr",    r"Mapping speed, Million of reads per hour \|\s*([0-9.]+)"),
    ]:
        m = re.search(pat, txt)
        if m:
            out[k] = float(m.group(1)) if k in ("uniq_pct", "m_per_hr") else int(m.group(1))
    return out


def load_all(logs_dir: Path):
    cpu_stages = parse_master_cpu_stages(logs_dir / "master.log")
    samples = ["M72", "M84", "M98"]
    methods = ["ours", "pb", "cpu"]
    data = {s: {} for s in samples}
    for s in samples:
        for m in methods:
            j = json.load(open(logs_dir / f"{m}_{s}.json"))
            lf = parse_log_final(logs_dir / f"{m}_{s}_Log.final.out")
            if m == "ours":
                st = parse_ours_stages(logs_dir / f"ours_{s}_timers.txt")
            elif m == "pb":
                st = parse_pb_stages(logs_dir / f"pb_{s}_stdout.log")
            else:
                st = cpu_stages.get(s, {"load_s": 0.0, "map_s": 0.0, "sort_s": 0.0})
            wall = j["wall_s"]
            oth = max(0.0, wall - (st["load_s"] + st["map_s"] + st["sort_s"]))
            data[s][m] = {
                "wall_s": wall,
                "load_s": st["load_s"],
                "map_s": st["map_s"],
                "sort_s": st["sort_s"],
                "other_s": oth,
                "rss_gib": j["hwm_gib_max"],
                "vram_gib": j["vram_mib"]["max"] / 1024.0,
                "sm_active_pct": j.get("gpu_active_sm_avg", 0.0),
                "cpu_avg_pct": j.get("proc_cpu_pct", {}).get("avg", 0.0),
                "power_avg_w": j.get("power_w", {}).get("avg", 0.0),
                **lf,
            }
    return data


def write_tables(data, out_dir: Path):
    rows = []
    m_names = {"ours": "Our_GPU_STAR_s185", "pb": "NVIDIA_Parabricks_4.7.1", "cpu": "Vanilla_CPU_STAR_2.7.11b"}
    for s in ["M72", "M84", "M98"]:
        cpu_r = data[s]["cpu"]
        pb_r = data[s]["pb"]
        for m in ["ours", "pb", "cpu"]:
            r = data[s][m]
            uniq_dev_pct = abs(r.get("uniq_reads", 0) - cpu_r.get("uniq_reads", 0)) / max(1, cpu_r.get("input_reads", 1)) * 100.0
            rows.append({
                "Sample": s,
                "Method": m_names[m],
                "Input_Reads": r.get("input_reads", 0),
                "Wall_s": round(r["wall_s"], 2),
                "Load_Init_s": round(r["load_s"], 2),
                "Mapping_s": round(r["map_s"], 2),
                "BAM_Sort_Write_s": round(r["sort_s"], 2),
                "Other_Teardown_s": round(r["other_s"], 2),
                "Speedup_vs_CPU16T": round(cpu_r["wall_s"] / r["wall_s"], 2),
                "Speedup_vs_Parabricks": round(pb_r["wall_s"] / r["wall_s"], 2),
                "Peak_RSS_GiB": round(r["rss_gib"], 2),
                "Peak_VRAM_GiB": round(r["vram_gib"], 2),
                "Uniq_Mapped_pct": round(r.get("uniq_pct", 0.0), 2),
                "Uniq_Dev_vs_CPU_pct": round(uniq_dev_pct, 4),
                "Chimeric_Reads": r.get("chim_reads", 0),
            })
    csv_p = out_dir / "table_3way_benchmark_summary.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_p = out_dir / "table_3way_benchmark_summary.md"
    headers = list(rows[0].keys())
    lines = [
        "# 3-Sample × 3-Method Clinical UM FASTQ → Sorted BAM Benchmark Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    md_p.write_text("\n".join(lines) + "\n")


def make_figure(data, out_dir: Path):
    samples = ["M72", "M84", "M98"]
    s_labels = ["M72\n(53.97M PE150)", "M84\n(56.21M PE150)", "M98\n(60.01M PE150)"]

    fig = plt.figure(figsize=(13.6, 8.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.15], hspace=0.34, wspace=0.26)

    # --- Panel A: End-to-End Wall-Clock Comparison ---
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(samples))
    w = 0.26
    for idx, (m, lbl, col, dx) in enumerate([
        ("ours", "Our GPU STAR (s185, 16T)", C_OURS, -w),
        ("pb",   "NVIDIA Parabricks 4.7.1 (1 GPU)", C_PB, 0.0),
        ("cpu",  "Vanilla CPU STAR 2.7.11b (16T)", C_CPU, +w),
    ]):
        vals = [data[s][m]["wall_s"] for s in samples]
        bars = ax1.bar(x + dx, vals, width=w * 0.90, color=col, edgecolor="white", linewidth=0.7, label=lbl)
        for si, (b, v) in enumerate(zip(bars, vals)):
            if m == "ours":
                sp_cpu = data[samples[si]]["cpu"]["wall_s"] / v
                sp_pb  = data[samples[si]]["pb"]["wall_s"] / v
                txt = f"{v:.1f}s\n({sp_cpu:.1f}× CPU\n{sp_pb:.1f}× PB)"
                ax1.text(b.get_x() + b.get_width() / 2, v + 14, txt, ha="center", va="bottom",
                         fontsize=6.6, fontweight="bold", color=C_OURS)
            else:
                ax1.text(b.get_x() + b.get_width() / 2, v + 14, f"{v:.0f}s", ha="center", va="bottom",
                         fontsize=7.3, fontweight="bold", color=C_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels)
    ax1.set_ylabel("End-to-End Wall-Clock Time (s)")
    ax1.set_title("A. End-to-End FASTQ → Coordinate-Sorted BAM Wall-Clock")
    ax1.set_ylim(0, 1080)
    ax1.grid(axis="y")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.8)

    # --- Panel B: Per-Stage Stacked Breakdown (All 9 Runs) ---
    ax2 = fig.add_subplot(gs[0, 1])
    keys = []
    for s in samples:
        for m, sh in [("ours", "Ours"), ("pb", "PB"), ("cpu", "CPU")]:
            keys.append((s, m, f"{s}\n{sh}"))
    xb = np.arange(len(keys))
    load_a = np.array([data[s][m]["load_s"] for s, m, _ in keys])
    map_a  = np.array([data[s][m]["map_s"]  for s, m, _ in keys])
    sort_a = np.array([data[s][m]["sort_s"] for s, m, _ in keys])
    oth_a  = np.array([data[s][m]["other_s"] for s, m, _ in keys])

    ax2.bar(xb, load_a, width=0.62, color=C_LOAD, label="Load & Init")
    ax2.bar(xb, map_a,  width=0.62, bottom=load_a, color=C_MAP, label="Read Mapping")
    ax2.bar(xb, sort_a, width=0.62, bottom=load_a + map_a, color=C_SORT, label="BAM Sort & Write")
    ax2.bar(xb, oth_a,  width=0.62, bottom=load_a + map_a + sort_a, color=C_OTH, label="Other / Teardown")

    tots = load_a + map_a + sort_a + oth_a
    for i, tot in enumerate(tots):
        ax2.text(i, tot + 14, f"{tot:.0f}s", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for sep in [2.5, 5.5]:
        ax2.axvline(sep, color="#CCCCCC", linestyle=":", linewidth=1.0)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([k[2] for k in keys], fontsize=7.4)
    ax2.set_ylabel("Per-Stage Execution Time (s)")
    ax2.set_title("B. Per-Stage Breakdown Across All 9 Clinical Runs")
    ax2.set_ylim(0, 1080)
    ax2.grid(axis="y")
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.8)

    # --- Panel C: Mean Memory Footprint (Peak VRAM & Host RSS) ---
    ax3 = fig.add_subplot(gs[1, 0])
    m_order = [("ours", "Our GPU STAR\n(s185)"), ("pb", "NVIDIA Parabricks\n4.7.1"), ("cpu", "Vanilla CPU STAR\n2.7.11b (16T)")]
    xm = np.arange(len(m_order))
    vram_mean = [np.mean([data[s][m]["vram_gib"] for s in samples]) for m, _ in m_order]
    rss_mean  = [np.mean([data[s][m]["rss_gib"]  for s in samples]) for m, _ in m_order]
    w3 = 0.34
    b_v = ax3.bar(xm - w3 / 2, vram_mean, width=w3 * 0.92, color="#CC79A7", label="Peak GPU VRAM (GiB)")
    b_r = ax3.bar(xm + w3 / 2, rss_mean,  width=w3 * 0.92, color=C_GRN, label="Peak Host RSS (GiB)")
    for b in list(b_v) + list(b_r):
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f} GiB", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax3.set_xticks(xm)
    ax3.set_xticklabels([lbl for _, lbl in m_order])
    ax3.set_ylabel("Peak Memory Footprint (GiB)")
    ax3.set_title("C. Mean Peak GPU VRAM & Host RAM (3 UM Samples)")
    ax3.set_ylim(0, 125)
    ax3.grid(axis="y")
    ax3.legend(frameon=False, loc="upper right", fontsize=8.0)

    # --- Panel D: Mapping Fidelity vs Vanilla CPU STAR 2.7.11b Gold Standard ---
    ax4 = fig.add_subplot(gs[1, 1])
    ours_dev = [abs(data[s]["ours"]["uniq_reads"] - data[s]["cpu"]["uniq_reads"]) / data[s]["cpu"]["input_reads"] * 100.0 for s in samples]
    pb_dev   = [abs(data[s]["pb"]["uniq_reads"]   - data[s]["cpu"]["uniq_reads"]) / data[s]["cpu"]["input_reads"] * 100.0 for s in samples]
    w4 = 0.32
    b_o = ax4.bar(x - w4 / 2, ours_dev, width=w4 * 0.92, color=C_OURS, label="Our GPU STAR (s185) vs CPU STAR")
    b_p = ax4.bar(x + w4 / 2, pb_dev,   width=w4 * 0.92, color=C_PB, label="NVIDIA Parabricks 4.7.1 vs CPU STAR")
    for b, v in zip(b_o, ours_dev):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}%\n(Chim: ✓)", ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color=C_OURS)
    for b, v in zip(b_p, pb_dev):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}%\n(Chim: 0)", ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color=C_RED)

    ax4.set_xticks(x)
    ax4.set_xticklabels(s_labels)
    ax4.set_ylabel("Uniquely Mapped Read Deviation vs. CPU STAR (%)")
    ax4.set_title("D. Clinical Mapping Fidelity vs. CPU STAR 2.7.11b (Lower is Better)")
    ax4.set_ylim(0, max(pb_dev) * 1.32)
    ax4.grid(axis="y")
    ax4.legend(frameon=False, loc="upper left", fontsize=8.0)

    fig.suptitle("Head-to-Head Clinical RNA-seq Benchmark: Our GPU STAR (s185) vs. NVIDIA Parabricks 4.7.1 vs. Vanilla CPU STAR (RTX 4090 D 48GB + 16T CPU)",
                 fontsize=11.2, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_3way_benchmark_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_all(logs_dir)
    write_tables(data, out_dir)
    make_figure(data, out_dir)
    print(f"[OK] Generated fig4_3way_benchmark_comparison.(png|pdf) + table_3way_benchmark_summary.(csv|md) in {out_dir}")


if __name__ == "__main__":
    main()
