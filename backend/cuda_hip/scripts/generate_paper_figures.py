#!/usr/bin/env python3
"""
Generate publication-ready multi-panel figures (PNG 300 DPI + PDF) and summary tables
from monitored UM clinical RNA-seq telemetry logs (um_s183_logs, um_s184v2_logs, um_s185_logs).

Usage:
    python3 generate_paper_figures.py --logs-root <dir_containing_um_s18*_logs> --out-dir <output_dir>
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# Publication-grade styling (Nature / Bioinformatics palette - colorblind safe)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE   = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN  = "#009E73"
C_RED    = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY    = "#56B4E9"
C_GRAY   = "#7F7F7F"
C_DARK   = "#2B2B2B"

# Verified CPU STAR 2.7.11b 16T baselines (wall-clock / mapping speed on same UM samples)
CPU_BASELINE = {
    "M72_Coord":  {"reads": 53970512, "wall_s": 1724.8, "m_per_hr": 112.64},
    "M98_Coord":  {"reads": 60012838, "wall_s": 1611.8, "m_per_hr": 134.04},
    "M72_nfcore": {"reads": 53970512, "wall_s": 1724.8, "m_per_hr": 112.64},
}


def parse_timers(timer_path: Path):
    res = {}
    if not timer_path.exists():
        return res
    txt = timer_path.read_text(errors="ignore")
    m = re.search(r"total Metal GPU kernel time = ([0-9.]+) ms", txt)
    if m:
        res["gpu_kernel_s"] = float(m.group(1)) / 1000.0
    m = re.search(r"Tier-2/3 hits:.*?=\s*(\d+)\s*reads", txt)
    if m:
        res["tier23_hits"] = int(m.group(1))
    m = re.search(r"(\d+)\s+GPU queries", txt)
    if m:
        res["gpu_queries"] = int(m.group(1))
    for key in ["idxBind", "prodWait", "gpuWait", "cpuConsume", "loopTotal", "parFlush", "seqCat", "prodLoad"]:
        m = re.search(rf"{key}=([0-9.]+)ms", txt)
        if m:
            res[f"mt_{key}_s"] = float(m.group(1)) / 1000.0
    for key in ["genomeLoad", "transcriptome", "samHdr", "RAchunk", "mapRun", "unsortClose", "freeGen", "outputSJ", "quants", "bamSort", "total"]:
        m = re.search(rf"\b{key}=([0-9.]+)ms", txt)
        if m:
            res[f"pt_{key}_s"] = float(m.group(1)) / 1000.0
    return res


def parse_log_final(log_path: Path):
    res = {}
    if not log_path.exists():
        return res
    txt = log_path.read_text(errors="ignore")
    m = re.search(r"Mapping speed, Million of reads per hour \|\s*([0-9.]+)", txt)
    if m:
        res["m_per_hr"] = float(m.group(1))
    m = re.search(r"Number of input reads \|\s*(\d+)", txt)
    if m:
        res["input_reads"] = int(m.group(1))
    m = re.search(r"Uniquely mapped reads number \|\s*(\d+)", txt)
    if m:
        res["uniq_reads"] = int(m.group(1))
    return res


def load_run(logs_root: Path, ver_dir: str, prefix: str, run_num: int):
    d = logs_root / ver_dir
    js_p = d / f"{prefix}.json"
    if not js_p.exists():
        return None
    j = json.load(open(js_p))
    t = parse_timers(d / f"r{run_num}_timers.txt")
    lf = parse_log_final(d / f"r{run_num}_Log.final.out")
    rec = {
        "wall_s": j.get("wall_s", 0.0),
        "rss_max_gib": j.get("hwm_gib_max", j.get("rss_gib", {}).get("max", 0.0)),
        "vram_max_gib": j.get("vram_mib", {}).get("max", 0.0) / 1024.0,
        "gpu_sm_active": j.get("gpu_active_sm_avg", 0.0),
        "gpu_active_win_s": j.get("gpu_active_window_s", 0.0),
        "cpu_avg_pct": j.get("proc_cpu_pct", {}).get("avg", 0.0),
        "cpu_active_pct": j.get("gpu_active_cpu_avg", 0.0),
        "power_avg_w": j.get("power_w", {}).get("avg", 0.0),
        "csv_path": d / f"{prefix}.csv",
    }
    rec.update(t)
    rec.update(lf)
    return rec


def load_timeseries_csv(csv_path: Path):
    cols = {"t": [], "cpu": [], "rss": [], "sm": [], "vram": [], "wmbps": [], "power": []}
    if not csv_path.exists():
        return cols
    with open(csv_path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            def gf(k, default=0.0):
                try:
                    return float(row.get(k, default) or default)
                except ValueError:
                    return default
            cols["t"].append(gf("t_s") if "t_s" in row else gf("elapsed_s"))
            cols["cpu"].append(gf("proc_cpu_pct"))
            cols["rss"].append(gf("rss_gib"))
            cols["sm"].append(gf("gpu_sm_pct"))
            cols["vram"].append(gf("vram_mib") / 1024.0)
            cols["wmbps"].append(gf("proc_wbytes_mbps"))
            cols["power"].append(gf("power_w"))
    return {k: np.array(v) for k, v in cols.items()}


def make_fig1(data, out_dir: Path):
    fig = plt.figure(figsize=(12.6, 4.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.25)

    # Panel A: End-to-End Wall-Clock Progression
    ax1 = fig.add_subplot(gs[0])
    versions = [v for v in ["s183", "s184v2", "s185"] if v in data]
    ver_labels = {"s183": "s183\n(Base GPU)", "s184v2": "s184v2\n(45k/7k+nf-core)", "s185": "s185\n(Pass2B+Async)"}
    x = np.arange(len(versions))
    w = 0.27

    runs_meta = [
        ("M72_Coord",  "M72 Coord (53.97M)",  C_BLUE,   -w),
        ("M98_Coord",  "M98 Coord (60.01M)",  C_GREEN,   0.0),
        ("M72_nfcore", "M72 nf-core (53.97M)", C_ORANGE, +w),
    ]
    for rk, label, col, dx in runs_meta:
        vals = [data[v][rk]["wall_s"] if rk in data[v] else 0.0 for v in versions]
        bars = ax1.bar(x + dx, vals, width=w * 0.90, color=col, edgecolor="white", linewidth=0.7, label=label)
        for b, val in zip(bars, vals):
            if val > 0:
                sp = CPU_BASELINE[rk]["wall_s"] / val
                ax1.text(b.get_x() + b.get_width() / 2, val + 2.0, f"{val:.1f}s\n({sp:.1f}×)",
                         ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_DARK)

    ax1.axhline(100.0, color=C_RED, linestyle=":", linewidth=1.1, label="100 s target")
    ax1.set_xticks(x)
    ax1.set_xticklabels([ver_labels[v] for v in versions])
    ax1.set_ylabel("End-to-End Wall-Clock Time (s)")
    ax1.set_title("A. Clinical UM Wall-Clock Progression & Speedup vs. CPU 16T")
    ax1.set_ylim(0, max(178, max(data[v][rk]["wall_s"] for v in versions for rk in data[v]) * 1.28))
    ax1.grid(axis="y")
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.6)

    # Panel B: Per-Stage Stacked Breakdown (M72 Coord & M98 Coord across versions)
    ax2 = fig.add_subplot(gs[1])
    bar_keys = []
    for rk, short in [("M72_Coord", "M72"), ("M98_Coord", "M98")]:
        for v in versions:
            if rk in data[v]:
                bar_keys.append((v, rk, f"{short}\n{v}"))

    xb = np.arange(len(bar_keys))
    init_s, map_s, sj_s, sort_s, exit_s = [], [], [], [], []
    for v, rk, _ in bar_keys:
        r = data[v][rk]
        ini = r.get("pt_genomeLoad_s", 0) + r.get("pt_transcriptome_s", 0) + r.get("pt_RAchunk_s", 0) + r.get("pt_samHdr_s", 0)
        mp = r.get("pt_mapRun_s", 0)
        sj = r.get("pt_outputSJ_s", 0) + r.get("pt_quants_s", 0) + r.get("pt_freeGen_s", 0)
        sr = r.get("pt_bamSort_s", 0) + r.get("pt_unsortClose_s", 0)
        ex = max(0.0, r["wall_s"] - r.get("pt_total_s", ini + mp + sj + sr))
        init_s.append(ini); map_s.append(mp); sj_s.append(sj); sort_s.append(sr); exit_s.append(ex)

    init_s, map_s, sj_s, sort_s, exit_s = map(np.array, (init_s, map_s, sj_s, sort_s, exit_s))
    ax2.bar(xb, init_s, width=0.58, color=C_SKY, label="Load & Init")
    ax2.bar(xb, map_s,  width=0.58, bottom=init_s, color=C_BLUE, label="GPU+CPU Mapping")
    ax2.bar(xb, sj_s,   width=0.58, bottom=init_s + map_s, color=C_PURPLE, label="SJ + GeneCounts")
    ax2.bar(xb, sort_s, width=0.58, bottom=init_s + map_s + sj_s, color=C_ORANGE, label="BAM Sort + BGZF")
    ax2.bar(xb, exit_s, width=0.58, bottom=init_s + map_s + sj_s + sort_s, color=C_GRAY, label="Process Teardown")

    totals = init_s + map_s + sj_s + sort_s + exit_s
    for i, tot in enumerate(totals):
        ax2.text(i, tot + 1.8, f"{tot:.1f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        if map_s[i] > 15:
            ax2.text(i, init_s[i] + map_s[i] / 2, f"{map_s[i]:.1f}s", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        if sort_s[i] > 8:
            ax2.text(i, init_s[i] + map_s[i] + sj_s[i] + sort_s[i] / 2, f"{sort_s[i]:.1f}s", ha="center", va="center", fontsize=7.2, color=C_DARK, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([k[2] for k in bar_keys], fontsize=7.8)
    ax2.set_ylabel("Wall-Clock Time Breakdown (s)")
    ax2.set_title("B. Per-Stage Execution Breakdown (Coord Mode)")
    ax2.set_ylim(0, max(totals) * 1.32)
    ax2.grid(axis="y")
    ax2.legend(frameon=False, loc="upper center", ncol=3, fontsize=7.2)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_optimization_trajectory.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(data, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    versions = [v for v in ["s183", "s184v2", "s185"] if v in data]

    # Panel A: GPU Kernel vs CPU Consume vs gpuWait (M72 & M98 Coord)
    labels = []
    gpu_k, cpu_c, gpu_w = [], [], []
    for rk, short in [("M72_Coord", "M72"), ("M98_Coord", "M98")]:
        for v in versions:
            if rk in data[v]:
                r = data[v][rk]
                labels.append(f"{short}\n{v}")
                gpu_k.append(r.get("gpu_kernel_s", 0.0))
                cpu_c.append(r.get("mt_cpuConsume_s", 0.0))
                gpu_w.append(r.get("mt_gpuWait_s", 0.0))

    x = np.arange(len(labels))
    w = 0.27
    b1 = ax1.bar(x - w, gpu_k, width=w * 0.92, color=C_BLUE, label="GPU Kernel Time")
    b2 = ax1.bar(x,     cpu_c, width=w * 0.92, color=C_GREEN, label="CPU Consume Time")
    b3 = ax1.bar(x + w, gpu_w, width=w * 0.92, color=C_RED, label="gpuWait Stall")

    for bars in (b1, b2, b3):
        for b in bars:
            val = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}" if val >= 1 else f"{val:.2f}",
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Pipeline Component Time (s)")
    ax1.set_title("A. GPU–CPU Pipeline Equilibrium & Stall Elimination")
    ax1.set_ylim(0, max(max(gpu_k), max(cpu_c)) * 1.28)
    ax1.grid(axis="y")
    ax1.legend(frameon=False, loc="upper center", ncol=3, fontsize=7.6)

    # Panel B: GPU Active SM% vs CPU Active Utilization
    sm_vals, cpu_vals = [], []
    for rk, _ in [("M72_Coord", "M72"), ("M98_Coord", "M98")]:
        for v in versions:
            if rk in data[v]:
                r = data[v][rk]
                sm_vals.append(r.get("gpu_sm_active", 0.0))
                cpu_vals.append(r.get("cpu_active_pct", 0.0) / 16.0)  # % of 16 threads

    w2 = 0.36
    b_sm = ax2.bar(x - w2 / 2, sm_vals, width=w2 * 0.92, color=C_ORANGE, label="GPU Active SM Util (%)")
    b_cp = ax2.bar(x + w2 / 2, cpu_vals, width=w2 * 0.92, color=C_SKY, label="CPU Active Util (% of 16T)")
    for b in list(b_sm) + list(b_cp):
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax2.axhline(100.0, color=C_GRAY, linestyle=":", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Hardware Utilization (%)")
    ax2.set_title("B. Active Mapping Phase Hardware Saturation")
    ax2.set_ylim(0, 128)
    ax2.grid(axis="y")
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.0)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_gpu_cpu_equilibrium.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(data, out_dir: Path):
    ver = "s185" if "s185" in data else sorted(data.keys())[-1]
    runs = [
        ("M72_Coord",  f"M72 Coord ({ver}, 53.97M PE150)"),
        ("M98_Coord",  f"M98 Coord ({ver}, 60.01M PE150)"),
        ("M72_nfcore", f"M72 Exact nf-core ({ver}, 53.97M PE150)"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 7.8), sharex="col")

    for col_i, (rk, title) in enumerate(runs):
        r = data[ver].get(rk)
        if not r:
            continue
        ts = load_timeseries_csv(r["csv_path"])
        t = ts["t"]
        map_end = r.get("pt_genomeLoad_s", 0) + r.get("pt_transcriptome_s", 0) + r.get("pt_RAchunk_s", 0) + r.get("pt_mapRun_s", 0)
        xmax = max(float(t[-1]) if len(t) else 0.0, r["wall_s"]) * 1.03

        # Row 0: GPU SM% and CPU% (normalized to 16T)
        ax0 = axes[0, col_i]
        ax0.plot(t, ts["sm"], color=C_ORANGE, linewidth=1.35, label="GPU SM (%)")
        ax0.plot(t, ts["cpu"] / 16.0, color=C_BLUE, linewidth=1.35, label="CPU (% of 16T)")
        if map_end > 0 and map_end < r["wall_s"]:
            ax0.axvline(map_end, color=C_RED, linestyle="--", linewidth=0.95, alpha=0.85)
            ax0.text(map_end - 1.5, 114, "bamSort →" if "Coord" in rk else "close →", ha="right", fontsize=7.5, fontweight="bold", color=C_RED)
        ax0.set_title(title, fontsize=9.5)
        ax0.set_ylim(0, 126)
        ax0.set_xlim(0, xmax)
        ax0.grid(True)
        if col_i == 0:
            ax0.set_ylabel("Compute Util (%)")
            ax0.legend(frameon=False, loc="lower left", fontsize=7.5)

        # Row 1: Host RSS (GiB) & GPU VRAM (GiB)
        ax1 = axes[1, col_i]
        ax1.fill_between(t, ts["rss"], color=C_GREEN, alpha=0.22)
        ax1.plot(t, ts["rss"], color=C_GREEN, linewidth=1.35, label="Host RSS (GiB)")
        ax1.plot(t, ts["vram"], color=C_PURPLE, linewidth=1.35, linestyle="-.", label="GPU VRAM (GiB)")
        if map_end > 0 and map_end < r["wall_s"]:
            ax1.axvline(map_end, color=C_RED, linestyle="--", linewidth=0.95, alpha=0.85)
        ax1.set_ylim(0, 82)
        ax1.set_xlim(0, xmax)
        ax1.grid(True)
        if col_i == 0:
            ax1.set_ylabel("Memory (GiB)")
            ax1.legend(frameon=False, loc="upper left", fontsize=7.5)

        # Row 2: Disk Write (MB/s) & GPU Power (W)
        ax2 = axes[2, col_i]
        ax2.fill_between(t, ts["wmbps"], color=C_SKY, alpha=0.35)
        ax2.plot(t, ts["wmbps"], color=C_BLUE, linewidth=1.15, label="Disk Write (MB/s)")
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.plot(t, ts["power"], color=C_RED, linewidth=1.15, alpha=0.85, label="GPU Power (W)")
        ax2_r.set_ylim(0, 150)
        if col_i < 2:
            ax2_r.set_yticklabels([])
        else:
            ax2_r.set_ylabel("GPU Power (W)", color=C_RED)
        if map_end > 0 and map_end < r["wall_s"]:
            ax2.axvline(map_end, color=C_RED, linestyle="--", linewidth=0.95, alpha=0.85)
        ax2.set_xlabel("Elapsed Wall-Clock Time (s)")
        ax2.set_xlim(0, xmax)
        ax2.grid(True)
        if col_i == 0:
            ax2.set_ylabel("Disk Write (MB/s)")
            h1, l1 = ax2.get_legend_handles_labels()
            h2, l2 = ax2_r.get_legend_handles_labels()
            ax2.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7.3)

    fig.suptitle(f"System Resource Telemetry Profiles on Real UM Clinical RNA-seq Samples ({ver}, RTX 4090 D 48GB + 16T CPU)",
                 fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_system_telemetry_profiles.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_tables(data, out_dir: Path):
    rows = []
    for ver in ["s183", "s184v2", "s185"]:
        if ver not in data:
            continue
        for rk in ["M72_Coord", "M98_Coord", "M72_nfcore"]:
            r = data[ver].get(rk)
            if not r:
                continue
            sp = CPU_BASELINE[rk]["wall_s"] / r["wall_s"] if r["wall_s"] > 0 else 0.0
            rows.append({
                "Version": ver,
                "Workload": rk,
                "Input_Reads": r.get("input_reads", CPU_BASELINE[rk]["reads"]),
                "Wall_s": round(r["wall_s"], 3),
                "PhaseTimer_s": round(r.get("pt_total_s", 0.0), 3),
                "Speedup_vs_CPU16T": round(sp, 2),
                "Mapping_M_per_hr": round(r.get("m_per_hr", 0.0), 2),
                "GPU_Kernel_s": round(r.get("gpu_kernel_s", 0.0), 2),
                "CPU_Consume_s": round(r.get("mt_cpuConsume_s", 0.0), 2),
                "gpuWait_s": round(r.get("mt_gpuWait_s", 0.0), 3),
                "bamSort_or_Close_s": round(r.get("pt_bamSort_s", 0.0) + r.get("pt_unsortClose_s", 0.0), 3),
                "GPU_SM_Active_pct": round(r.get("gpu_sm_active", 0.0), 2),
                "RSS_Max_GiB": round(r["rss_max_gib"], 2),
                "VRAM_Max_GiB": round(r["vram_max_gib"], 2),
            })

    csv_p = out_dir / "table_um_clinical_benchmark_summary.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_p = out_dir / "table_um_clinical_benchmark_summary.md"
    headers = list(rows[0].keys())
    lines = [
        "# UM Clinical RNA-seq Benchmark Telemetry Summary (s183 → s185)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    md_p.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    logs_root = Path(args.logs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ver_map = {
        "s183": "um_s183_logs",
        "s184v2": "um_s184v2_logs",
        "s185": "um_s185_logs",
    }
    data = {}
    for ver, dname in ver_map.items():
        if not (logs_root / dname).exists():
            continue
        data[ver] = {}
        for rk, pfx, rnum in [
            ("M72_Coord", "r1_m72_coord", 1),
            ("M98_Coord", "r2_m98_coord", 2),
            ("M72_nfcore", "r3_m72_nfcore", 3),
        ]:
            rec = load_run(logs_root, dname, pfx, rnum)
            if rec:
                data[ver][rk] = rec

    make_fig1(data, out_dir)
    make_fig2(data, out_dir)
    make_fig3(data, out_dir)
    write_tables(data, out_dir)
    print(f"[OK] Generated 3 publication-ready figures (PNG+PDF) + CSV/MD tables in {out_dir}")


if __name__ == "__main__":
    main()
