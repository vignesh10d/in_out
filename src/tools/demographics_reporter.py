"""
demographics_reporter.py
========================
Offline analytics reporter that reads a track_results.jsonl file produced by
rtsp_mivolo.py and prints + saves a session-level summary.

Usage:
    python demographics_reporter.py --jsonl track_results.jsonl [--out summary.json]
"""

import argparse
import json
import os
from collections import defaultdict


def load_records(jsonl_path: str) -> list:
    records = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def compute_summary(records: list) -> dict:
    if not records:
        return {}

    total = len(records)

    # Gender distribution
    gender_counts = defaultdict(int)
    for r in records:
        gender_counts[r.get("gender", "Unknown")] += 1

    # Age group distribution
    age_group_counts = defaultdict(int)
    for r in records:
        age_group_counts[r.get("age_group", "Unknown")] += 1

    # Average age overall
    ages = [r["age"] for r in records if "age" in r]
    avg_age_overall = round(sum(ages) / len(ages), 1) if ages else 0.0

    # Average age per gender
    gender_ages = defaultdict(list)
    for r in records:
        gender_ages[r.get("gender", "Unknown")].append(r.get("age", 0))
    avg_age_by_gender = {
        g: round(sum(a) / len(a), 1) for g, a in gender_ages.items() if a
    }

    # Frame count distribution (proxy for dwell time)
    frame_counts = [r.get("frame_count", 0) for r in records]
    avg_frames = round(sum(frame_counts) / len(frame_counts), 1) if frame_counts else 0

    # Confidence distribution
    confs = [r.get("ema_conf", None) for r in records if r.get("ema_conf") is not None]
    avg_conf = round(sum(confs) / len(confs), 3) if confs else None

    # Time window
    times = sorted([r["first_seen"] for r in records if "first_seen" in r])
    time_window = {"start": times[0], "end": times[-1]} if times else {}

    return {
        "total_visitors": total,
        "time_window": time_window,
        "gender": {
            "counts": dict(gender_counts),
            "pct": {
                g: round(c / total * 100, 1)
                for g, c in gender_counts.items()
            },
        },
        "age_group": {
            "counts": dict(age_group_counts),
            "pct": {
                g: round(c / total * 100, 1)
                for g, c in age_group_counts.items()
            },
        },
        "age": {
            "average_overall": avg_age_overall,
            "average_by_gender": avg_age_by_gender,
        },
        "dwell": {
            "avg_frames_per_visitor": avg_frames,
        },
        "quality": {
            "avg_ema_conf": avg_conf,
        },
    }


def print_summary(summary: dict):
    print("\n" + "=" * 52)
    print("  SESSION DEMOGRAPHICS REPORT")
    print("=" * 52)
    print(f"  Total Unique Visitors : {summary['total_visitors']}")
    if summary.get("time_window"):
        print(f"  First Seen            : {summary['time_window']['start']}")
        print(f"  Last Seen             : {summary['time_window']['end']}")

    print("\n  --- Gender ---")
    for g, cnt in summary["gender"]["counts"].items():
        pct = summary["gender"]["pct"].get(g, 0)
        print(f"    {g:<10}: {cnt:>4}  ({pct:.1f}%)")

    print("\n  --- Age Groups ---")
    for g, cnt in summary["age_group"]["counts"].items():
        pct = summary["age_group"]["pct"].get(g, 0)
        print(f"    {g:<15}: {cnt:>4}  ({pct:.1f}%)")

    print(f"\n  --- Age ---")
    print(f"    Overall Average    : {summary['age']['average_overall']} yrs")
    for g, avg in summary["age"]["average_by_gender"].items():
        print(f"    Avg ({g:<7})  : {avg} yrs")

    print(f"\n  --- Dwell ---")
    print(f"    Avg Frames/Visitor : {summary['dwell']['avg_frames_per_visitor']}")

    if summary["quality"]["avg_ema_conf"] is not None:
        print(f"\n  --- Quality ---")
        print(f"    Avg EMA Confidence : {summary['quality']['avg_ema_conf']:.3f}")

    print("=" * 52 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Demographics JSONL Analytics Reporter")
    parser.add_argument("--jsonl", type=str, required=True, help="Path to track_results.jsonl")
    parser.add_argument("--out", type=str, default="", help="Optional path to save summary JSON")
    args = parser.parse_args()

    if not os.path.exists(args.jsonl):
        print(f"[ERROR] File not found: {args.jsonl}")
        return

    records = load_records(args.jsonl)
    print(f"[INFO] Loaded {len(records)} records from {args.jsonl}")

    if not records:
        print("[WARN] No records found. Nothing to report.")
        return

    summary = compute_summary(records)
    print_summary(summary)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[INFO] Summary saved to: {args.out}")


if __name__ == "__main__":
    main()
