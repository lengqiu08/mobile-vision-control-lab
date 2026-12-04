#!/usr/bin/env python3
"""B 段：跑仿真，输出表格。`--json` 给 CI / 画图用。"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lvc.sim import (  # noqa: E402
    SimConfig,
    find_instability_threshold,
    run_sim,
    sweep_fps,
    sweep_gain,
    sweep_latency,
)


def table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    ap.add_argument("--fps", type=float, default=60.0)
    args = ap.parse_args()

    lat = sweep_latency(fps=args.fps)
    fps_rows = sweep_fps(latency_ms=16.0)
    base = run_sim(SimConfig(compensation=False)).metrics
    thr = find_instability_threshold()
    gain_rows = sweep_gain()

    payload = {
        "config": {"fps": args.fps, "rpm": SimConfig().rpm, "seed": SimConfig().seed},
        "baseline_no_compensation": base,
        "latency_sweep": lat,
        "fps_sweep": fps_rows,
        "instability": thr,
        "gain_sweep_at_66ms": gain_rows,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print("## 延迟 vs 残差（60fps，补偿开）\n")
    print(
        table(
            lat,
            ["latency_ms", "effective_latency_ms", "rms_err", "p95_abs_err", "max_abs_err", "settle_s"],
        )
    )
    print(f"\n## 不补偿的基线\n\nrms_err = {base['rms_err']} px, max = {base['max_abs_err']} px\n")
    print("## 帧率 vs 残差（16ms 延迟）\n")
    print(table(fps_rows, ["fps", "rms_err", "p95_abs_err", "max_abs_err", "cmd_jitter"]))
    print("\n## 高延迟下用增益换稳定（66ms，4 帧）\n")
    print(table(gain_rows, ["kp", "rms_err", "p95_abs_err", "max_abs_err"]))
    print(
        f"\n## 失稳阈值\n\n延迟超过 **{thr['threshold_ms']} ms** 后，"
        f"闭环残差({thr.get('rms_err')} px) 反而大于不补偿({thr['baseline_rms']} px)。\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
