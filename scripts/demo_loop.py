#!/usr/bin/env python3
"""C 段：跑闭环。

默认在内存里跑（合成靶场 + 检测器 + 控制器），不需要手机，CI 里也一样。
``--device bridge`` 会把 `web/range.html` 推到手机上、用桥接通道读屏与注入，
用来验证「真机链路」这一段；跑之前请确认屏幕上是**你自己**的靶场页面。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lvc.bridge import NullInjector, SyntheticSource  # noqa: E402
from lvc.control import RecoilController  # noqa: E402
from lvc.detect import BlobDetector  # noqa: E402
from lvc.loop import ClosedLoop, LoopConfig  # noqa: E402
from lvc.range import RangeWorld  # noqa: E402
from lvc.sim import ak_pattern  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_synthetic(steps: int, seed: int) -> dict:
    world = RangeWorld(seed=seed)
    inj = NullInjector()
    loop = ClosedLoop(
        world,
        SyntheticSource(world),
        BlobDetector(),
        RecoilController(ak_pattern()),
        inj,
        LoopConfig(steps=steps),
    )
    res = loop.run()
    m = res.metrics()
    m["source"] = "synthetic"
    m["injected_moves"] = len(inj.moves)
    return m


def run_device(base: str, steps: int) -> dict:
    from lvc.bridge import Bridge, BridgeInjector, BridgeSource, BridgeError

    bridge = Bridge(base=base)
    world = RangeWorld()  # 只用来借准星坐标与尺寸，真值不参与决策
    loop = ClosedLoop(
        world,
        BridgeSource(bridge, stride=4),
        BlobDetector(),
        RecoilController(ak_pattern()),
        BridgeInjector(bridge),
        LoopConfig(steps=steps, realtime=True),
    )
    try:
        return {"source": "device", **loop.run().metrics()}
    except BridgeError as exc:
        return {"source": "device", "error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", choices=["bridge"], default=None)
    ap.add_argument("--base", default="http://127.0.0.1:3091")
    args = ap.parse_args()

    if args.device:
        print(
            "提示：先把 web/range.html 在手机上打开，并确认屏幕上是它。",
            file=sys.stderr,
        )
        print(json.dumps(run_device(args.base, args.steps), ensure_ascii=False, indent=2))
        return 0

    print(json.dumps(run_synthetic(args.steps, args.seed), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
