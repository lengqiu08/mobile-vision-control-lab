"""C 段：闭环。

把三块接起来，跑一个「看 → 算 → 动 → 再看」的完整回路：

    source.read() → detector.detect() → 选目标 → 算误差
                  → controller.update() → injector 发出位移

闭环里唯一的「真值」来自检测器，不用靶场内部坐标作弊——否则测的是仿真器，
不是链路。同样地，扰动（后坐力）以「相机平移」注入靶场，控制器看不见它，
只能靠误差反馈去追。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .control import RecoilController
from .detect import Detection, select_target
from .range import RangeWorld


@dataclass
class LoopConfig:
    steps: int = 240
    dt: float = 1.0 / 60.0
    fire_threshold_px: float = 7.0
    recoil_px: float = 3.2  # 每发的后坐力（触摸像素等价）
    realtime: bool = False  # True 则按真实时间推进（真机用）


@dataclass
class LoopResult:
    errors: list[float] = field(default_factory=list)
    fires: int = 0
    hits: int = 0
    detections: int = 0
    steps: int = 0

    def metrics(self) -> dict:
        e = [abs(x) for x in self.errors]
        if not e:
            return {}
        m = sum(e) / len(e)
        return {
            "steps": self.steps,
            "detections": self.detections,
            "fires": self.fires,
            "hits": self.hits,
            "hit_rate": round(self.hits / self.fires, 3) if self.fires else 0.0,
            "mean_abs_err": round(m, 2),
            "max_abs_err": round(max(e), 2),
            "p95_abs_err": round(sorted(e)[min(len(e) - 1, int(0.95 * len(e)))], 2),
        }


class ClosedLoop:
    def __init__(
        self,
        world: RangeWorld,
        source,
        detector,
        controller: RecoilController,
        injector,
        cfg: LoopConfig | None = None,
    ) -> None:
        self.world = world
        self.source = source
        self.detector = detector
        self.controller = controller
        self.injector = injector
        self.cfg = cfg or LoopConfig()

    def run(self) -> LoopResult:
        res = LoopResult()
        cfg = self.cfg
        cx, cy = self.world.crosshair
        last = time.perf_counter()
        shots = 0

        for i in range(cfg.steps):
            frame = self.source.read()
            dets = self.detector.detect(frame.rgb, frame.width, frame.height)
            res.detections += len(dets)
            tgt: Detection | None = select_target(dets, cx, cy)
            if tgt is None:
                err = (0.0, 0.0)
            else:
                err = (tgt.x - cx, tgt.y - cy)
                res.errors.append(math.hypot(*err))

            now = time.perf_counter()
            dt = (now - last) if cfg.realtime else cfg.dt
            last = now
            cmd = self.controller.update(max(dt, 1e-3), err)

            # 控制器输出 = 手指位移 = 相机反向转动
            if cmd != (0, 0):
                self.world.shift(-cmd[0], -cmd[1])
                self.injector.move(int(cmd[0]), int(cmd[1]), getattr(frame, "observation_id", None))

            # 对准了就开火，开火带来后坐力，闭环继续追
            if tgt is not None and math.hypot(*err) < cfg.fire_threshold_px:
                if self.world.hit(tgt.x, tgt.y):
                    res.hits += 1
                res.fires += 1
                self.controller.note_shots(res.fires)
                self.world.shift(0.0, -cfg.recoil_px)  # 视角上跳，目标整体下移
            self.world.step(dt if cfg.realtime else cfg.dt)
            res.steps += 1

        return res
