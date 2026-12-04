#!/usr/bin/env python3
"""A 段：在真机上量延迟。

    python scripts/bench_device.py --mode bridge      # DSHA 桥（推荐先试这个）
    python scripts/bench_device.py --mode adb         # 需要 adb 可达
    python scripts/bench_device.py --mode probe       # 只探测通道能力，不注入

注意：跑之前请确认目标屏幕是**你自己的**测试界面。这个脚本会在屏幕中央
点按/滑动若干次，别对着别人的应用跑。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lvc.bench import bench_adb, bench_bridge, write_report  # noqa: E402


def probe_bridge(base: str) -> dict:
    from lvc.bridge import Bridge, BridgeError

    out: dict = {"mode": "probe"}
    try:
        bridge = Bridge(base=base)
        out["device"] = bridge.device()
    except BridgeError as exc:
        out["device_error"] = str(exc)
        return out
    try:
        shot = bridge.call("/app/ui/screenshot")
        out["screenshot"] = {k: v for k, v in shot.items() if k != "image"}
    except BridgeError as exc:
        out["screenshot_error"] = str(exc)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bridge", "adb", "probe"], default="bridge")
    ap.add_argument("--base", default="http://127.0.0.1:3091")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--x", type=int, default=540)
    ap.add_argument("--y", type=int, default=1200)
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args()

    if args.mode == "probe":
        print(json.dumps(probe_bridge(args.base), ensure_ascii=False, indent=2))
        return 0

    if args.mode == "bridge":
        from lvc.bridge import Bridge

        rep = bench_bridge(Bridge(base=args.base), n=args.n, x=args.x, y=args.y)
    else:
        from lvc.bridge import AdbInjector, AdbSource

        src, inj = AdbSource(), AdbInjector()
        rep = bench_adb(src, inj, n=args.n, x=args.x, y=args.y)

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"bench-{rep.mode}-{int(time.time())}.json")
    write_report(rep, path)
    print(rep.to_markdown())
    print(f"\n结果写入 {path}")
    return 0 if rep.capture.get("n") else 1


if __name__ == "__main__":
    raise SystemExit(main())
