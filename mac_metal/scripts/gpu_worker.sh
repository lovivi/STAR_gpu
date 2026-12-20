#!/bin/bash
# ==============================================================================
# gpubio Metal GPU Bridge Worker v2.0 (Zero-Maintenance Supervisor)
# Run ONCE in a normal macOS Terminal:
#   bash /Volumes/nvme2t/project/gpubio/mac_metal/scripts/gpu_worker.sh
#
# Features:
#   1. Auto-cleans any leftover stuck jobs / lldb / stale worker on startup
#   2. Process-group isolation (setsid) + stdin=/dev/null (never hangs on input)
#   3. Real-time streaming output to both Terminal and job.log
#   4. Per-job watchdog timeout (default 600s) -> kills entire process group
#   5. Instant remote cancellation via .gpu_bridge/job.cancel
#   6. Live 2s heartbeat (.gpu_bridge/worker.heartbeat) for fail-fast client check
#   7. Zero-touch self-hot-reload when gpu_worker.sh is updated on disk
# ==============================================================================

set -u
export COPYFILE_DISABLE=1

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
BRIDGE_DIR="/Volumes/nvme2t/project/gpubio/mac_metal/.gpu_bridge"
mkdir -p "$BRIDGE_DIR"

# Clean up any leftover stuck job.running.sh or lldb from old v1 worker runs
if [ -f "$BRIDGE_DIR/worker.pid" ]; then
    OLD_PID="$(cat "$BRIDGE_DIR/worker.pid" 2>/dev/null || true)"
    if [ -n "$OLD_PID" ] && [ "$OLD_PID" != "$$" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "[Worker] Stopping previous worker instance (PID $OLD_PID)..."
        kill -TERM "$OLD_PID" 2>/dev/null || true
        sleep 0.5
        kill -KILL "$OLD_PID" 2>/dev/null || true
    fi
fi
pkill -9 -f "$BRIDGE_DIR/job.running.sh" 2>/dev/null || true
killall -9 lldb 2>/dev/null || true

find "$BRIDGE_DIR" -name '._*' -delete 2>/dev/null || true
rm -f "$BRIDGE_DIR"/job.running.sh "$BRIDGE_DIR"/job.cancel

exec /usr/bin/python3 -u - "$SCRIPT_PATH" "$BRIDGE_DIR" << 'PYEOF'
import hashlib
import os
import re
import select
import signal
import subprocess
import sys
import time

SCRIPT_PATH = sys.argv[1]
BRIDGE_DIR = sys.argv[2]
PID_FILE = os.path.join(BRIDGE_DIR, "worker.pid")
HB_FILE = os.path.join(BRIDGE_DIR, "worker.heartbeat")
JOB_SH = os.path.join(BRIDGE_DIR, "job.sh")
JOB_RUN = os.path.join(BRIDGE_DIR, "job.running.sh")
CANCEL_FILE = os.path.join(BRIDGE_DIR, "job.cancel")
DEFAULT_TIMEOUT_SEC = 900


def file_sha256(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return ""


def write_atomic(path: str, content: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
    except OSError:
        pass


def update_heartbeat(state: str, detail: str = "") -> None:
    now = time.time()
    write_atomic(HB_FILE, f"{now:.3f} {os.getpid()} {state} {detail}\n")


def clean_appledouble_and_old_logs() -> None:
    now = time.time()
    try:
        for fn in os.listdir(BRIDGE_DIR):
            fp = os.path.join(BRIDGE_DIR, fn)
            if fn.startswith("._"):
                try:
                    os.remove(fp)
                except OSError:
                    pass
            elif fn.startswith(("job.log.", "job.done.")):
                try:
                    if now - os.path.getmtime(fp) > 600:
                        os.remove(fp)
                except OSError:
                    pass
    except OSError:
        pass


def kill_process_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        pass
    deadline = time.time() + 1.0
    while time.time() < deadline:
        try:
            os.killpg(pgid, 0)
            time.sleep(0.1)
        except OSError:
            return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def parse_job_headers(script_text: str):
    job_id = ""
    timeout_sec = DEFAULT_TIMEOUT_SEC
    for line in script_text.splitlines()[:10]:
        m_id = re.match(r"^#\s*JOB_ID=(.+)$", line.strip())
        if m_id:
            job_id = m_id.group(1).strip()
        m_to = re.match(r"^#\s*TIMEOUT=(\d+)$", line.strip())
        if m_to:
            timeout_sec = max(5, int(m_to.group(1)))
    return job_id, timeout_sec


def run_one_job() -> None:
    for stale in (CANCEL_FILE, os.path.join(BRIDGE_DIR, "job.done"), os.path.join(BRIDGE_DIR, "job.log")):
        try:
            os.remove(stale)
        except OSError:
            pass

    try:
        os.replace(JOB_SH, JOB_RUN)
        os.chmod(JOB_RUN, 0o755)
    except OSError as e:
        print(f"[Worker] Failed to claim job.sh: {e}", flush=True)
        return

    try:
        with open(JOB_RUN, "r", encoding="utf-8", errors="replace") as f:
            script_text = f.read()
    except OSError as e:
        script_text = f"# read error: {e}\n"

    job_id, timeout_sec = parse_job_headers(script_text)
    log_main = os.path.join(BRIDGE_DIR, "job.log")
    log_id = os.path.join(BRIDGE_DIR, f"job.log.{job_id}") if job_id else None
    done_main = os.path.join(BRIDGE_DIR, "job.done")
    done_id = os.path.join(BRIDGE_DIR, f"job.done.{job_id}") if job_id else None

    ts_str = time.strftime("%H:%M:%S")
    print(f"\n>>> [{ts_str}] Executing GPU job (id={job_id or 'legacy'}, timeout={timeout_sec}s):", flush=True)
    print(script_text.rstrip("\n"), flush=True)
    print("-" * 62, flush=True)

    env = os.environ.copy()
    env["COPYFILE_DISABLE"] = "1"

    log_f = open(log_main, "wb")
    log_id_f = open(log_id, "wb") if log_id else None

    proc = subprocess.Popen(
        ["/bin/bash", JOB_RUN],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # Own POSIX process group (pgid == proc.pid)
        env=env,
    )
    pgid = proc.pid
    start_t = time.time()
    last_hb = 0.0
    timed_out = False
    cancelled = False

    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)

    try:
        while True:
            now = time.time()
            if now - last_hb >= 1.5:
                update_heartbeat("RUNNING", f"id={job_id or 'legacy'} elapsed={now - start_t:.1f}s")
                last_hb = now

            if os.path.exists(CANCEL_FILE):
                cancelled = True
                try:
                    os.remove(CANCEL_FILE)
                except OSError:
                    pass
                msg = f"\n[Worker] Remote cancel requested after {now - start_t:.1f}s; killing process group {pgid}.\n".encode()
                sys.stdout.buffer.write(msg)
                sys.stdout.buffer.flush()
                log_f.write(msg)
                if log_id_f:
                    log_id_f.write(msg)
                kill_process_group(pgid)
                break

            if now - start_t > timeout_sec:
                timed_out = True
                msg = f"\n[Worker] Watchdog timeout ({timeout_sec}s) exceeded; killing process group {pgid}.\n".encode()
                sys.stdout.buffer.write(msg)
                sys.stdout.buffer.flush()
                log_f.write(msg)
                if log_id_f:
                    log_id_f.write(msg)
                kill_process_group(pgid)
                break

            rlist, _, _ = select.select([fd], [], [], 0.2)
            if rlist:
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    chunk = b""
                if chunk:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                    log_f.write(chunk)
                    log_f.flush()
                    if log_id_f:
                        log_id_f.write(chunk)
                        log_id_f.flush()
                else:
                    if proc.poll() is not None:
                        break
            else:
                if proc.poll() is not None:
                    # Drain any remaining buffered bytes
                    while True:
                        try:
                            rem = os.read(fd, 65536)
                            if not rem:
                                break
                            sys.stdout.buffer.write(rem)
                            log_f.write(rem)
                            if log_id_f:
                                log_id_f.write(rem)
                        except OSError:
                            break
                    sys.stdout.buffer.flush()
                    break

        proc.wait(timeout=3.0)
    except Exception as exc:
        err_msg = f"\n[Worker] Supervisor exception: {exc}\n".encode()
        log_f.write(err_msg)
        if log_id_f:
            log_id_f.write(err_msg)
        kill_process_group(pgid)
    finally:
        # Ensure zero stray background child processes remain in pgid
        kill_process_group(pgid)
        log_f.close()
        if log_id_f:
            log_id_f.close()
        try:
            os.remove(JOB_RUN)
        except OSError:
            pass

    if cancelled:
        rc = 130
    elif timed_out:
        rc = 124
    else:
        rc = proc.returncode if proc.returncode is not None else 1
        if rc < 0:
            rc = 128 + (-rc)  # POSIX shell signal exit code convention (e.g. SIGSEGV -> 139)

    if done_id:
        write_atomic(done_id, f"{rc}\n")
    write_atomic(done_main, f"{rc}\n")

    elapsed = time.time() - start_t
    ts_end = time.strftime("%H:%M:%S")
    print(f"<<< [{ts_end}] Finished in {elapsed:.2f}s with exit code: {rc} (ready for next job)", flush=True)


def main() -> None:
    initial_hash = file_sha256(SCRIPT_PATH)
    write_atomic(PID_FILE, f"{os.getpid()}\n")
    update_heartbeat("IDLE")

    print("=" * 66, flush=True)
    print(f" [gpubio Metal GPU Worker v2.0] PID={os.getpid()}", flush=True)
    print(f" Listening in : {BRIDGE_DIR}", flush=True)
    print(" Safeguards   : setsid pgid | stdin=/dev/null | timeout | remote-cancel | hot-reload", flush=True)
    print(" Leave this Terminal running in background; no restarts needed.", flush=True)
    print("=" * 66, flush=True)

    last_hb = 0.0
    last_clean = 0.0

    def handle_sigint(signum, frame):
        print("\n[Worker] Shutting down cleanly.", flush=True)
        for p in (PID_FILE, HB_FILE):
            try:
                os.remove(p)
            except OSError:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGTERM, handle_sigint)

    while True:
        now = time.time()
        if os.path.exists(CANCEL_FILE):
            try:
                os.remove(CANCEL_FILE)
            except OSError:
                pass

        if os.path.exists(JOB_SH):
            run_one_job()
            update_heartbeat("IDLE")
            last_hb = time.time()
            continue

        if now - last_hb >= 2.0:
            update_heartbeat("IDLE")
            last_hb = now
            # Check for zero-downtime self-hot-reload when idle
            cur_hash = file_sha256(SCRIPT_PATH)
            if cur_hash and initial_hash and cur_hash != initial_hash:
                print("[Worker] Detected updated gpu_worker.sh on disk; hot-reloading automatically...", flush=True)
                os.execv("/bin/bash", ["/bin/bash", SCRIPT_PATH])

        if now - last_clean >= 30.0:
            clean_appledouble_and_old_logs()
            last_clean = now

        time.sleep(0.25)


if __name__ == "__main__":
    main()
PYEOF
