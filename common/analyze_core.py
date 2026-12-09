"""Summarize raw receipts, preserving missing phases and pairing denominators."""
import argparse
import collections
import csv
import json
import math
import statistics
from pathlib import Path

from eval_core import read_rows


def median(values):
    return statistics.median(values) if values else None


def paired(left, right):
    keys = sorted(left.keys() & right.keys())
    return dict(n=len(keys),
                exact_output_agreement=sum(left[k]["answer"] == right[k]["answer"] for k in keys),
                verdict_flips=sum(left[k]["correct"] != right[k]["correct"] for k in keys),
                improved=sum(not left[k]["correct"] and right[k]["correct"] for k in keys),
                worsened=sum(left[k]["correct"] and not right[k]["correct"] for k in keys),
                flip_ids=[k for k in keys if left[k]["correct"] != right[k]["correct"]])


def calibration(ref, arm):
    first_text_equal = 0
    total = 0
    nll_ref, nll_arm, top_agreement, kl_bound = [], [], [], []
    for key in sorted(ref.keys() & arm.keys()):
        a, b = ref[key], arm[key]
        total += 1
        first_text_equal += a["first_token_text"] == b["first_token_text"]
        if (a["scores"] is None or b["scores"] is None
                or a["offset"] is None or b["offset"] is None):
            continue
        for u, v in zip(a["scores"][a["offset"]:], b["scores"][b["offset"]:]):
            if not u or not v or u["target"] != v["target"]:
                continue
            if u["logprob"] is not None and v["logprob"] is not None:
                nll_ref.append(-u["logprob"])
                nll_arm.append(-v["logprob"])
            p, q = u["top"], v["top"]
            if not p or not q:
                continue
            top_agreement.append(max(p, key=p.get) == max(q, key=q.get))
            shared = p.keys() & q.keys()
            if not shared:
                continue
            pp = 1 - sum(math.exp(p[k]) for k in shared)
            qq = 1 - sum(math.exp(q[k]) for k in shared)
            floor = 1e-12
            kl_bound.append(sum(math.exp(p[k]) * (p[k] - q[k]) for k in shared)
                            + max(pp, floor) * math.log(max(pp, floor) / max(qq, floor)))
    return dict(first_token_text_equal=first_text_equal, prompts=total,
                teacher_forced_top1_equal=sum(top_agreement), teacher_forced_top1_n=len(top_agreement),
                teacher_forced_nll_n=len(nll_ref),
                mean_reference_nll=statistics.mean(nll_ref) if nll_ref else None,
                mean_arm_nll=statistics.mean(nll_arm) if nll_arm else None,
                shared_top20_plus_tail_kl_n=len(kl_bound),
                mean_shared_top20_plus_tail_kl=statistics.mean(kl_bound) if kl_bound else None)


def summarize(directory, baseline):
    arms = {}
    all_quality = {}
    all_cal = {}
    for arm in sorted(path for path in directory.iterdir() if path.is_dir()):
        rows = [row for item in sorted(arm.glob("*.jsonl")) for row in read_rows(item)]
        quality = collections.defaultdict(dict)
        decode = collections.defaultdict(list)
        prefill = collections.defaultdict(list)
        for row in rows:
            kind = row.get("kind")
            if kind == "quality":
                group = quality[row["repeat"]]
                if row["id"] in group:
                    raise ValueError(f"duplicate receipt for {arm.name}, {row['repeat']}, {row['id']}")
                group[row["id"]] = row
            elif kind == "decode" and row["tokens_per_s"] is not None:
                decode[row["concurrency"]].append(row["tokens_per_s"])
            elif kind == "prefill":
                prefill[row["target"]].append(row)
        groups = collections.defaultdict(list)
        for row in quality[0].values():
            groups[row["task"]].append(row["correct"])
        telemetry = arm / "telemetry.csv"
        telemetry_summary = dict(samples=0, peak_temp_c=None, peak_w=None, peak_hbm_mib=None)
        if telemetry.exists():
            with telemetry.open(newline="") as source:
                samples = list(csv.DictReader(source))
            telemetry_summary["samples"] = len(samples)
            for field, output_key in (("temp_c", "peak_temp_c"), ("power_w", "peak_w"),
                                      ("hbm_mib", "peak_hbm_mib")):
                values = [float(r[field]) for r in samples if r.get(field) not in ("[N/A]", "", None)]
                telemetry_summary[output_key] = max(values, default=None)
        host_memory = arm / "memavailable.tsv"
        if host_memory.exists():
            telemetry_summary["min_host_available_bytes"] = min(
                int(line.split()[1]) for line in host_memory.read_text().splitlines())
        arms[arm.name] = dict(
            accuracy={task: dict(correct=sum(values), n=len(values))
                      for task, values in groups.items()},
            correct=sum(row["correct"] for row in quality[0].values()), n=len(quality[0]),
            rerun=paired(quality[0], quality[1]),
            rerun_correct=sum(row["correct"] for row in quality[1].values()),
            length_limited=[sum(row["finish"] == "length" for row in quality[i].values()) for i in (0, 1)],
            decode={k: dict(median_tokens_per_s=median(v), repeats=v) for k, v in decode.items()},
            prefill={k: dict(median_effective_tokens_per_s=median(
                [row["effective_tokens_per_s"] for row in v if row["exact_length"]]),
                actual_lengths=[row["actual"] for row in v], repeats=v) for k, v in prefill.items()},
            telemetry=telemetry_summary,
            errors=[r for r in rows if r["kind"].endswith("_error")],
            calibration_error_prompts=sum(bool(r.get("logprobs_error")) for r in rows
                                          if r["kind"] == "calibration"))
        memory = arm / "memory.json"
        if memory.exists():
            arms[arm.name]["memory"] = json.loads(memory.read_text())
        weights = arm / "weights.json"
        if weights.exists() and weights.stat().st_size:
            inventory = json.loads(weights.read_text())
            arms[arm.name]["weights"] = {k: v for k, v in inventory.items() if k != "shards"}
            ready_hbm = arms[arm.name].get("memory", {}).get("ready_delta_bytes")
            if ready_hbm is not None:
                arms[arm.name]["memory"]["serving_hbm_bits_per_reference_parameter"] = (
                    8*ready_hbm/inventory["reference_parameter_count"])
        all_quality[arm.name] = quality[0]
        all_cal[arm.name] = {r["id"]: r for r in rows if r["kind"] == "calibration"}
    if baseline in arms:
        for name, result in arms.items():
            result["versus_reference"] = paired(all_quality[baseline], all_quality[name])
            if all_cal[name]:
                result["calibration"] = calibration(all_cal[baseline], all_cal[name])
    return arms


def run(default_baseline):
    parser = argparse.ArgumentParser()
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--reference", default=default_baseline)
    args = parser.parse_args()
    print(json.dumps(summarize(args.receipts, args.reference), indent=2, allow_nan=False))
