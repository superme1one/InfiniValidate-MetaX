"""Recompute the C550 A/B results from the de-identified measurement files."""
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def timing(role):
    selected = [r for r in rows("c550_requests.csv") if r["role"] == role]
    grouped = {n: [] for n in range(1, 4)}
    seen = set()
    for row in selected:
        key = int(row["round"]), int(row["sample"])
        if key in seen or key[1] not in (1, 2, 3) or row["matches_reference"] != "1":
            raise ValueError("duplicate sample, invalid ID or failed output check")
        seen.add(key)
        ticks = [float(row[f"token_{i}_ms"]) for i in range(1, 17)]
        stop = float(row["stop_ms"])
        if not (math.isfinite(stop) and 0 < ticks[0] and ticks[-1] <= stop
                and all(a < b for a, b in zip(ticks, ticks[1:]))):
            raise ValueError("unexpected token clock")
        grouped[key[0]].append((ticks[0], (ticks[-1] - ticks[0]) / 15, stop))
    if any(len(v) != 3 for v in grouped.values()):
        raise ValueError("expected three rounds of three requests")
    medians = [median(median(r[i] for r in batch) for batch in grouped.values())
               for i in range(3)]
    seconds = sum(r[2] for batch in grouped.values() for r in batch) / 1000
    return medians + [16 * 16 * len(selected) / seconds]


def compare(label, before, after, throughput=False):
    pct = 100 * ((after / before - 1) if throughput else (1 - after / before))
    print(f"{label:27} {before:10.2f} -> {after:10.2f}  {pct:6.2f}%")


def main():
    print("C550 / BF16 / B16 / 2048 in / 16 out. Latency reduction or throughput gain.")
    control, candidate = timing("baseline"), timing("optimized")
    for i, label in enumerate(["TTFT (ms)", "TPOT (ms)", "Request (ms)", "Output tokens/s"]):
        compare(label, control[i], candidate[i], throughput=(i == 3))
    softmax = rows("softmax.csv")
    if len(softmax) != 3:
        raise ValueError("missing Softmax round")
    compare("Softmax A/B (ms)", *(median(float(row[role + "_cpu_service_ms"]) for row in softmax)
                                 for role in ("control", "candidate")))
    for experiment in ("single_vs_pair", "equal_vs_balanced"):
        data = [r for r in rows("dual_gpu.csv") if r["experiment"] == experiment]
        roles = ("control", "pair")
        if len(data) != 6 or {(r["role"], r["round"]) for r in data} != {
            (role, str(n)) for role in roles for n in range(1, 4)
        }:
            raise ValueError("invalid pair of rounds")
        compare(experiment + " (ms)", *(median(float(r["cpu_service_ms"]) for r in data
                                              if r["role"] == role) for role in roles))
    a = json.loads((ROOT / "accuracy.json").read_text(encoding="utf-8"))
    reduction = 1 - a["fp32_scores"]["rmse"] / a["before"]["rmse"]
    print(f"Mixed-precision logit RMSE reduction: {reduction:.2%}")
    print(f"Full FP32 logit RMSE (separate run): {a['full_fp32']['rmse']:.8f}")
    cases = rows("functional_v2.csv")
    if not cases or len({r["id"] for r in cases}) != len(cases):
        raise ValueError("empty or duplicate functional cases")
    passed = sum(r["status"] == "passed" for r in cases)
    print(f"Functional v2: {passed}/{len(cases)} passed")


if __name__ == "__main__":
    main()
