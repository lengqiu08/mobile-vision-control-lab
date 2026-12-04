#!/usr/bin/env python3
"""E 段：音游自动打歌仿真，输出评级表。

    python scripts/demo_rhythm.py              # 表格
    python scripts/demo_rhythm.py --json       # 机器可读
    python scripts/demo_rhythm.py --lanes 7 --bpm 165
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rhythm.chart import generate  # noqa: E402
from rhythm.sim import (  # noqa: E402
    SimConfig,
    run,
    sweep_fps,
    sweep_jitter,
    sweep_latency,
    sweep_lead,
)


def table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--bpm", type=float, default=143.0)
    ap.add_argument("--bars", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    chart = generate(bpm=args.bpm, bars=args.bars, lanes=args.lanes, seed=3)
    compensated = sweep_latency(chart)
    naive = sweep_lead(chart)
    fps_rows = sweep_fps(chart)
    jitter_rows = sweep_jitter(chart)
    base = run(chart, SimConfig(latency_ms=16)).metrics()

    payload = {
        "chart": {"lanes": chart.lanes, "bpm": chart.bpm, "notes": len(chart.notes),
                  "duration_s": round(chart.duration, 2)},
        "compensated": compensated,
        "no_lead": naive,
        "fps": fps_rows,
        "jitter": jitter_rows,
        "baseline": base,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"谱面：{chart.lanes}K / {chart.bpm:.0f} BPM / {len(chart.notes)} 音符 / "
        f"{chart.duration:.1f}s\n"
    )
    print("## 延迟（按实测延迟设 lead，做提前量补偿）\n")
    print(table(compensated, ["latency_ms", "accuracy", "perfect", "great", "good", "miss"]))
    print("\n## 同一组延迟，但不做提前量补偿\n")
    print(table(naive, ["latency_ms", "accuracy", "perfect", "great", "good", "bad"]))
    print("\n## 帧率（16ms 延迟）\n")
    print(table(fps_rows, ["fps", "accuracy", "perfect", "mean_abs_offset_ms"]))
    print("\n## 抖动（16ms 延迟）\n")
    print(table(jitter_rows, ["jitter_ms", "accuracy", "perfect", "great", "good"]))
    print("\n注：判定窗口按 PERFECT ±25ms / GREAT ±50ms / GOOD ±80ms / BAD ±110ms 计，"
          "接入具体游戏时以实测为准。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
