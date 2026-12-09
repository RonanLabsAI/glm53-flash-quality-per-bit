"""Run one isolated model server and capture UUID-scoped telemetry and evaluation."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

MIB = 1024**2
ROOT = Path(__file__).resolve().parents[1]


def gpu_row(uuid):
    query = "uuid,temperature.gpu,power.draw,clocks_throttle_reasons.active,memory.used,memory.total"
    result = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu="+query, "--format=csv,noheader,nounits"],
        text=True, timeout=10).strip().split(",")
    row = [item.strip() for item in result]
    if row[0] != uuid:
        raise RuntimeError(f"unexpected GPU identity {row}")
    return row


def available():
    with open("/proc/meminfo") as source:
        return next(int(line.split()[1])*1024 for line in source if line.startswith("MemAvailable:"))


def ready(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
            return response.status == 200 and bool(json.load(response).get("data"))
    except (OSError, ValueError):
        return False


def interrupted(number, frame):
    raise SystemExit(128 + number)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--study", choices=("qwen", "qpb"), required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--container")
    parser.add_argument("--phases", nargs="+")
    parser.add_argument("--min-available-gib", type=float, default=0)
    parser.add_argument("--startup-seconds", type=int, default=1200)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    command = args.command[1:]
    if not command or args.command[0] != "--":
        parser.error("expected -- followed by a server command")
    output = args.output / args.arm
    output.mkdir(parents=True)
    if ready(args.port):
        raise RuntimeError(f"port {args.port} already has a server")
    idle = gpu_row(args.uuid)
    if not args.min_available_gib and int(idle[4]) > 64:
        raise RuntimeError(f"exclusive GPU must have at most 64 MiB used; measured {idle[4]}")
    if float(idle[1]) >= 88:
        raise RuntimeError(f"GPU starts at {idle[1]} C")
    if args.container:
        exists = subprocess.run(["docker", "inspect", args.container], capture_output=True, check=False)
        if exists.returncode == 0:
            raise RuntimeError(f"container {args.container} already exists")
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": args.uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    host_before = available()
    server = worker = None
    failures = []
    csv_file = output / "telemetry.csv"
    with csv_file.open("x", buffering=1) as telemetry, (output / "server.log").open("x") as logs:
        writer = csv.writer(telemetry)
        writer.writerow(["utc", "uuid", "temp_c", "power_w", "clocks_throttle_reasons", "hbm_mib",
                         "hbm_total_mib"])
        def sample():
            row = gpu_row(args.uuid)
            writer.writerow([datetime.now(timezone.utc).isoformat(), *row])
            if row[1] != "[N/A]" and float(row[1]) >= 88:
                raise RuntimeError(f"thermal stop at {row[1]} C")
            mem = available()
            if args.min_available_gib:
                with (output / "memavailable.tsv").open("a") as receipt:
                    receipt.write(f"{datetime.now(timezone.utc).isoformat()}\t{mem}\n")
                if mem < args.min_available_gib * 1024**3:
                    raise RuntimeError(f"host-memory stop with {mem} bytes available")
            return row

        try:
            sample()
            (output / "command.json").write_text(json.dumps(dict(argv=command, gpu=args.uuid), indent=2)+"\n")
            server = subprocess.Popen(command, env=environment, stdout=logs, stderr=logs,
                                      start_new_session=True)
            deadline = time.monotonic() + args.startup_seconds
            while True:
                current = sample()
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"server did not become ready, process exit={server.poll()}")
                if ready(args.port):
                    break
                time.sleep(1)
            has_hbm = idle[4].isdigit() and current[4].isdigit()
            metadata = dict(gpu=args.uuid, idle_hbm_mib=int(idle[4]) if has_hbm else None,
                            ready_hbm_mib=int(current[4]) if has_hbm else None,
                            ready_delta_bytes=(int(current[4])-int(idle[4]))*MIB if has_hbm else None,
                            sample_resolution_bytes=MIB if has_hbm else None,
                            host_available_before_bytes=host_before,
                            host_available_ready_bytes=available())
            (output / "memory.json").write_text(json.dumps(metadata, indent=2)+"\n")
            script = "qwen4-3tier/run_eval.py" if args.study == "qwen" else "quality-per-bit/run_qpb.py"
            phases = ["speed", "quality"] + (["calibration"] if args.study == "qpb" else [])
            for phase in args.phases or phases:
                worker = subprocess.Popen(
                    [sys.executable, str(ROOT/script), "--base", f"http://127.0.0.1:{args.port}",
                     "--engine", args.engine, "--phase", phase, "--output", str(output/f"{phase}.jsonl")],
                    stdout=logs, stderr=logs, start_new_session=True)
                while worker.poll() is None:
                    sample()
                    if server.poll() is not None:
                        raise RuntimeError(f"server exited during {phase}, status={server.returncode}")
                    time.sleep(1)
                if worker.returncode:
                    failures.append(f"{phase} exit={worker.returncode}")
            if failures:
                raise RuntimeError(", ".join(failures))
        finally:
            if worker is not None and worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                worker.wait(timeout=10)
            if args.container and server is not None:
                cleanup = subprocess.run(["docker", "rm", "-f", args.container],
                                         stdout=logs, stderr=logs, check=False, timeout=30)
                still_exists = subprocess.run(["docker", "inspect", args.container],
                                              capture_output=True, check=False)
                if cleanup.returncode and still_exists.returncode == 0:
                    failures.append(f"cleanup failed for {args.container}")
            if server is not None and server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
            if failures:
                print(f"{args.arm}: {'; '.join(failures)}", file=sys.stderr)


if __name__ == "__main__":
    main()
