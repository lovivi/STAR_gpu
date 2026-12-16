#!/usr/bin/env python3
"""
sys_monitor.py — High-resolution (0.5s) system & GPU resource telemetry wrapper
for STAR_cuda_s15 / STAR_cpu tool-paper benchmarking.

Captures per-0.5s time-series CSV + phase-correlated summary:
  - Wall clock elapsed (s)
  - Target process tree: CPU% (total across all threads), user/sys delta, active threads,
    Host RSS (GiB), VmHWM (GiB), Process I/O read/write MB/s & cumulative GB (/proc/<pid>/io)
  - System-wide CPU: user%, sys%, iowait%, idle% (/proc/stat)
  - System-wide Disk I/O: read/write MB/s & cumulative GB (/proc/diskstats)
  - GPU (nvidia-smi): SM util%, Mem ctrl util%, VRAM used MiB, Power W, Temp C

Usage:
  python3 sys_monitor.py --out-csv monitor.csv --out-json monitor.json -- <command...>
"""
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict


def read_proc_stat():
    try:
        with open("/proc/stat", "r") as f:
            for line in f:
                if line.startswith("cpu "):
                    parts = [int(x) for x in line.split()[1:]]
                    # user, nice, system, idle, iowait, irq, softirq, steal
                    user = parts[0] + parts[1]
                    sys_t = parts[2] + (parts[5] if len(parts) > 5 else 0) + (parts[6] if len(parts) > 6 else 0)
                    idle = parts[3]
                    iowait = parts[4] if len(parts) > 4 else 0
                    total = sum(parts[:8])
                    return (user, sys_t, iowait, idle, total)
    except Exception:
        pass
    return None


def get_descendant_pids(root_pid):
    pids = set()
    try:
        children_map = defaultdict(list)
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/stat", "r") as f:
                    data = f.read()
                rparen = data.rfind(")")
                if rparen == -1:
                    continue
                fields = data[rparen + 2:].split()
                ppid = int(fields[1])
                children_map[ppid].append(pid)
            except Exception:
                continue
        stack = [root_pid]
        while stack:
            p = stack.pop()
            if p not in pids and os.path.exists(f"/proc/{p}"):
                pids.add(p)
                stack.extend(children_map.get(p, []))
    except Exception:
        if os.path.exists(f"/proc/{root_pid}"):
            pids.add(root_pid)
    return pids


def read_tree_metrics(root_pid, clk_tck):
    pids = get_descendant_pids(root_pid)
    if not pids:
        return None
    total_utime = 0
    total_stime = 0
    total_threads = 0
    total_rss_kb = 0
    max_hwm_kb = 0
    total_rchar = 0
    total_wchar = 0
    total_rbytes = 0
    total_wbytes = 0

    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat", "r") as f:
                data = f.read()
            rparen = data.rfind(")")
            fields = data[rparen + 2:].split()
            utime = int(fields[11])
            stime = int(fields[12])
            num_threads = int(fields[17])
            total_utime += utime
            total_stime += stime
            total_threads += num_threads
        except Exception:
            continue

        try:
            with open(f"/proc/{pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total_rss_kb += int(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        hwm = int(line.split()[1])
                        if hwm > max_hwm_kb:
                            max_hwm_kb = hwm
        except Exception:
            pass

        try:
            with open(f"/proc/{pid}/io", "r") as f:
                for line in f:
                    if line.startswith("rchar:"):
                        total_rchar += int(line.split()[1])
                    elif line.startswith("wchar:"):
                        total_wchar += int(line.split()[1])
                    elif line.startswith("read_bytes:"):
                        total_rbytes += int(line.split()[1])
                    elif line.startswith("write_bytes:"):
                        total_wbytes += int(line.split()[1])
        except Exception:
            pass

    return {
        "cpu_sec": (total_utime + total_stime) / float(clk_tck),
        "user_sec": total_utime / float(clk_tck),
        "sys_sec": total_stime / float(clk_tck),
        "threads": total_threads,
        "rss_gib": total_rss_kb / (1024.0 * 1024.0),
        "hwm_gib": max_hwm_kb / (1024.0 * 1024.0),
        "rchar": total_rchar,
        "wchar": total_wchar,
        "rbytes": total_rbytes,
        "wbytes": total_wbytes,
    }


def query_gpu():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode("utf-8", errors="ignore").strip()
        if not out:
            return None
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_sm_pct": float(parts[0]),
            "gpu_mem_pct": float(parts[1]),
            "vram_mib": float(parts[2]),
            "power_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]") else 0.0,
            "temp_c": float(parts[4]) if parts[4] not in ("N/A", "[N/A]") else 0.0,
        }
    except Exception:
        return None


def summarize_samples(samples, wall_s):
    if not samples:
        return {}

    def stats(key):
        vals = [s[key] for s in samples if s.get(key) is not None]
        if not vals:
            return {"avg": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        vals_sorted = sorted(vals)
        n = len(vals_sorted)
        return {
            "avg": round(sum(vals) / n, 2),
            "p50": round(vals_sorted[int(0.50 * (n - 1))], 2),
            "p95": round(vals_sorted[int(0.95 * (n - 1))], 2),
            "max": round(vals_sorted[-1], 2),
        }

    # Split into 4 quartile windows + active GPU window (gpu_sm_pct >= 5%)
    gpu_active = [s for s in samples if s["gpu_sm_pct"] >= 5.0]
    gpu_idle_post = []
    if gpu_active:
        last_gpu_t = gpu_active[-1]["t_s"]
        gpu_idle_post = [s for s in samples if s["t_s"] > last_gpu_t]

    summary = {
        "wall_s": round(wall_s, 3),
        "sample_count": len(samples),
        "proc_cpu_pct": stats("proc_cpu_pct"),
        "sys_user_pct": stats("sys_user_pct"),
        "sys_sys_pct": stats("sys_sys_pct"),
        "sys_iowait_pct": stats("sys_iowait_pct"),
        "threads": stats("threads"),
        "rss_gib": stats("rss_gib"),
        "hwm_gib_max": round(max(s["hwm_gib"] for s in samples), 3),
        "proc_rchar_mbps": stats("proc_rchar_mbps"),
        "proc_wchar_mbps": stats("proc_wchar_mbps"),
        "proc_rbytes_mbps": stats("proc_rbytes_mbps"),
        "proc_wbytes_mbps": stats("proc_wbytes_mbps"),
        "total_rchar_gb": round(samples[-1]["rchar_gb"], 3),
        "total_wchar_gb": round(samples[-1]["wchar_gb"], 3),
        "total_rbytes_gb": round(samples[-1]["rbytes_gb"], 3),
        "total_wbytes_gb": round(samples[-1]["wbytes_gb"], 3),
        "gpu_sm_pct": stats("gpu_sm_pct"),
        "gpu_mem_pct": stats("gpu_mem_pct"),
        "vram_mib": stats("vram_mib"),
        "power_w": stats("power_w"),
        "temp_c": stats("temp_c"),
        "gpu_active_window_s": round(
            (gpu_active[-1]["t_s"] - gpu_active[0]["t_s"]) if len(gpu_active) >= 2 else 0.0, 2
        ),
        "gpu_active_sm_avg": round(
            sum(s["gpu_sm_pct"] for s in gpu_active) / len(gpu_active), 2
        ) if gpu_active else 0.0,
        "gpu_active_cpu_avg": round(
            sum(s["proc_cpu_pct"] for s in gpu_active) / len(gpu_active), 2
        ) if gpu_active else 0.0,
        "post_gpu_window_s": round(
            (gpu_idle_post[-1]["t_s"] - gpu_idle_post[0]["t_s"]) if len(gpu_idle_post) >= 2 else 0.0, 2
        ),
        "post_gpu_cpu_avg": round(
            sum(s["proc_cpu_pct"] for s in gpu_idle_post) / len(gpu_idle_post), 2
        ) if gpu_idle_post else 0.0,
        "post_gpu_wbytes_mbps_avg": round(
            sum(s["proc_wbytes_mbps"] for s in gpu_idle_post) / len(gpu_idle_post), 2
        ) if gpu_idle_post else 0.0,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="High-resolution system & GPU resource monitor")
    parser.add_argument("--interval", type=float, default=0.5, help="Sampling interval in seconds")
    parser.add_argument("--out-csv", required=True, help="Output CSV path")
    parser.add_argument("--out-json", required=True, help="Output JSON summary path")
    parser.add_argument("--label", default="", help="Run label")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (after --)")
    args = parser.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        sys.stderr.write("ERROR: No command specified after --\n")
        sys.exit(2)

    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    t0 = time.monotonic()
    prev_t = t0
    prev_stat = read_proc_stat()
    prev_tree = None

    proc = subprocess.Popen(cmd)
    samples = []

    fieldnames = [
        "t_s", "proc_cpu_pct", "proc_user_pct", "proc_sys_pct", "threads",
        "rss_gib", "hwm_gib",
        "sys_user_pct", "sys_sys_pct", "sys_iowait_pct", "sys_idle_pct",
        "proc_rchar_mbps", "proc_wchar_mbps", "proc_rbytes_mbps", "proc_wbytes_mbps",
        "rchar_gb", "wchar_gb", "rbytes_gb", "wbytes_gb",
        "gpu_sm_pct", "gpu_mem_pct", "vram_mib", "power_w", "temp_c",
    ]

    with open(args.out_csv, "w", newline="") as csvf:
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()

        while True:
            ret = proc.poll()
            now = time.monotonic()
            dt = max(now - prev_t, 1e-6)

            cur_stat = read_proc_stat()
            cur_tree = read_tree_metrics(proc.pid, clk_tck)
            gpu = query_gpu() or {
                "gpu_sm_pct": 0.0, "gpu_mem_pct": 0.0, "vram_mib": 0.0,
                "power_w": 0.0, "temp_c": 0.0,
            }

            sys_u = sys_s = sys_io = sys_id = 0.0
            if cur_stat and prev_stat:
                du = cur_stat[0] - prev_stat[0]
                ds = cur_stat[1] - prev_stat[1]
                dio = cur_stat[2] - prev_stat[2]
                did = cur_stat[3] - prev_stat[3]
                dtot = max(cur_stat[4] - prev_stat[4], 1)
                sys_u = 100.0 * du / dtot
                sys_s = 100.0 * ds / dtot
                sys_io = 100.0 * dio / dtot
                sys_id = 100.0 * did / dtot

            p_cpu = p_user = p_sys = 0.0
            rchar_mbps = wchar_mbps = rbytes_mbps = wbytes_mbps = 0.0
            if cur_tree:
                if prev_tree:
                    d_cpu = max(0.0, cur_tree["cpu_sec"] - prev_tree["cpu_sec"])
                    d_usr = max(0.0, cur_tree["user_sec"] - prev_tree["user_sec"])
                    d_sys = max(0.0, cur_tree["sys_sec"] - prev_tree["sys_sec"])
                    p_cpu = 100.0 * d_cpu / dt
                    p_user = 100.0 * d_usr / dt
                    p_sys = 100.0 * d_sys / dt
                    rchar_mbps = max(0, cur_tree["rchar"] - prev_tree["rchar"]) / (1048576.0 * dt)
                    wchar_mbps = max(0, cur_tree["wchar"] - prev_tree["wchar"]) / (1048576.0 * dt)
                    rbytes_mbps = max(0, cur_tree["rbytes"] - prev_tree["rbytes"]) / (1048576.0 * dt)
                    wbytes_mbps = max(0, cur_tree["wbytes"] - prev_tree["wbytes"]) / (1048576.0 * dt)

                row = {
                    "t_s": round(now - t0, 2),
                    "proc_cpu_pct": round(p_cpu, 1),
                    "proc_user_pct": round(p_user, 1),
                    "proc_sys_pct": round(p_sys, 1),
                    "threads": cur_tree["threads"],
                    "rss_gib": round(cur_tree["rss_gib"], 3),
                    "hwm_gib": round(cur_tree["hwm_gib"], 3),
                    "sys_user_pct": round(sys_u, 1),
                    "sys_sys_pct": round(sys_s, 1),
                    "sys_iowait_pct": round(sys_io, 1),
                    "sys_idle_pct": round(sys_id, 1),
                    "proc_rchar_mbps": round(rchar_mbps, 1),
                    "proc_wchar_mbps": round(wchar_mbps, 1),
                    "proc_rbytes_mbps": round(rbytes_mbps, 1),
                    "proc_wbytes_mbps": round(wbytes_mbps, 1),
                    "rchar_gb": round(cur_tree["rchar"] / 1e9, 3),
                    "wchar_gb": round(cur_tree["wchar"] / 1e9, 3),
                    "rbytes_gb": round(cur_tree["rbytes"] / 1e9, 3),
                    "wbytes_gb": round(cur_tree["wbytes"] / 1e9, 3),
                    "gpu_sm_pct": gpu["gpu_sm_pct"],
                    "gpu_mem_pct": gpu["gpu_mem_pct"],
                    "vram_mib": gpu["vram_mib"],
                    "power_w": gpu["power_w"],
                    "temp_c": gpu["temp_c"],
                }
                writer.writerow(row)
                samples.append(row)
                prev_tree = cur_tree

            prev_stat = cur_stat
            prev_t = now

            if ret is not None:
                break
            time.sleep(args.interval)

    wall_s = time.monotonic() - t0
    summary = summarize_samples(samples, wall_s)
    summary["label"] = args.label
    summary["exit_code"] = ret

    with open(args.out_json, "w") as jf:
        json.dump(summary, jf, indent=2)

    sys.stderr.write(
        f"[SysMonitor:{args.label}] wall={summary.get('wall_s', 0)}s "
        f"CPU(avg={summary.get('proc_cpu_pct', {}).get('avg', 0)}% max={summary.get('proc_cpu_pct', {}).get('max', 0)}%) "
        f"iowait(avg={summary.get('sys_iowait_pct', {}).get('avg', 0)}% max={summary.get('sys_iowait_pct', {}).get('max', 0)}%) "
        f"RSS(max={summary.get('hwm_gib_max', 0)}GiB) "
        f"GPU_SM(avg={summary.get('gpu_sm_pct', {}).get('avg', 0)}% active_avg={summary.get('gpu_active_sm_avg', 0)}% active_win={summary.get('gpu_active_window_s', 0)}s) "
        f"VRAM(max={summary.get('vram_mib', {}).get('max', 0)}MiB) "
        f"IO(rchar={summary.get('total_rchar_gb', 0)}GB wchar={summary.get('total_wchar_gb', 0)}GB "
        f"diskR={summary.get('total_rbytes_gb', 0)}GB diskW={summary.get('total_wbytes_gb', 0)}GB)\n"
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
