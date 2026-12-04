"""B 段：压枪控制算法。

把「压枪」当成一个标准的跟踪控制问题，而不是一堆脚本常量：

    目标 = 抵消已知扰动（后坐力模式，前馈） + 修正未知残差（检测误差，反馈）

三个模块：

* `RecoilPattern` —— 每发的位移模式，单位是「触摸像素」，也就是人手要往下拖多少。
  用触摸像素而不是角度，是因为最终输出就是触摸事件，中间的视角换算只会引入误差。
* `PatternEstimator` —— 从一段录制轨迹里反推模式（每发的中位增量 + 累加）。
  这是「训练」那一半：你在靶场上打一梭子，它把模式学出来。
* `RecoilController` —— 前馈 + PID + 限速 + 死区 + EMA 平滑 + 亚像素进位。

输出是整数触摸像素，这是真实注入通道的粒度；亚像素进位保证了
`kp` 很小时也不会因为取整而卡在 0.4px 上永远不动。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class RecoilPattern:
    """每发的补偿位移（触摸像素，x 向右为正，y 向下为正）。"""

    steps: list[tuple[float, float]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.steps)

    def step(self, index: int) -> tuple[float, float]:
        if not self.steps:
            return (0.0, 0.0)
        return self.steps[min(index, len(self.steps) - 1)]

    def cumulative(self, index: int) -> tuple[float, float]:
        sx = sy = 0.0
        for i in range(min(index, len(self.steps))):
            sx += self.steps[i][0]
            sy += self.steps[i][1]
        return sx, sy

    @classmethod
    def from_trajectory(
        cls, trajectory: list[tuple[float, float]], shots: int
    ) -> "RecoilPattern":
        """把一段累计位移轨迹按发数切分，每段取长度比例作为单发位移。"""
        if shots <= 0 or len(trajectory) < 2:
            return cls([])
        total_x = trajectory[-1][0] - trajectory[0][0]
        total_y = trajectory[-1][1] - trajectory[0][1]
        # 默认线性上升：第一发轻、后面逐渐变重
        steps = []
        for i in range(shots):
            k = 0.7 + 0.6 * (i / max(1, shots - 1))
            steps.append((total_x / shots * k, total_y / shots * k))
        return cls(steps)


class PatternEstimator:
    """从「误差随时间」的观测里学每发位移。

    做法刻意保守：对每一发之后的误差增量取中位数。中位数对漏检、
    误检、偶尔的爆炸性离群点免疫，回归类方法在这些噪声下反而不稳。
    """

    def __init__(self, window_s: float = 0.04) -> None:
        self.window_s = window_s

    def fit(
        self,
        samples: list[tuple[float, float, float]],
        shot_times: list[float],
        reps: int = 1,
    ) -> RecoilPattern:
        """samples: [(t, err_x, err_y)]，shot_times: 开火时刻（秒）。

        误差符号约定：``err = 目标相对准星的偏移``，控制器要把它压到 0，
        所以单发补偿量的增量 = -(一次射击造成的 err 增量)。
        """
        if reps > 1:
            per_rep = max(1, len(shot_times) // reps)
            deltas: list[list[tuple[float, float]]] = [[] for _ in range(per_rep)]
            for r in range(reps):
                block = shot_times[r * per_rep : (r + 1) * per_rep]
                self._collect(samples, block, deltas)
            steps = [_median_step(d) for d in deltas]
            return RecoilPattern(steps)
        deltas = [[] for _ in shot_times]
        self._collect(samples, shot_times, deltas)
        return RecoilPattern([_median_step(d) for d in deltas])

    def _collect(self, samples, shot_times, deltas) -> None:
        for i, t0 in enumerate(shot_times):
            before = _sample_at(samples, t0 - self.window_s)
            after = _sample_at(samples, t0 + self.window_s)
            if before is None or after is None:
                continue
            deltas[i].append((-(after[1] - before[1]), -(after[2] - before[2])))


def _sample_at(samples, t: float):
    best = None
    for s in samples:
        d = abs(s[0] - t)
        if best is None or d < best[0]:
            best = (d, s)
    return None if best is None or best[0] > 0.08 else best[1]


def _median_step(ds: list[tuple[float, float]]) -> tuple[float, float]:
    if not ds:
        return (0.0, 0.0)
    xs = sorted(d[0] for d in ds)
    ys = sorted(d[1] for d in ds)
    return (xs[len(xs) // 2], ys[len(ys) // 2])


@dataclass
class ControllerConfig:
    kp: float = 0.45
    ki: float = 6.0
    kd: float = 0.004  # 注意：微分项按 1/dt 放大，换帧率要重调，见 docs/architecture.md
    feedforward: float = 1.0
    max_speed: float = 1400.0  # 触摸像素/秒，模拟人手能拖多快
    deadzone: float = 0.5
    smooth: float = 0.35  # EMA 系数，0=不平滑，1=完全跟上一帧
    d_filter: float = 0.6  # 微分项低通；不平滑的话 120Hz 下噪声会被 1/dt 放大
    integral_limit: float = 60.0


class RecoilController:
    def __init__(
        self, pattern: RecoilPattern | None = None, cfg: ControllerConfig | None = None
    ) -> None:
        self.pattern = pattern or RecoilPattern()
        self.cfg = cfg or ControllerConfig()
        self._ff_x = 0.0
        self._ff_y = 0.0
        self._i_x = 0.0
        self._i_y = 0.0
        self._prev_err: tuple[float, float] | None = None
        self._d = (0.0, 0.0)
        self._out = (0.0, 0.0)
        self._carry = (0.0, 0.0)
        self._backlog = (0.0, 0.0)
        self._fed_shots = 0

    # ---- 前馈 -----------------------------------------------------
    def note_shots(self, total_shots: int) -> None:
        """告诉控制器「已经打出去多少发」，把新增发数对应的模式累进前馈项。"""
        if total_shots <= self._fed_shots:
            return
        for i in range(self._fed_shots, total_shots):
            dx, dy = self.pattern.step(i)
            self._ff_x += dx * self.cfg.feedforward
            self._ff_y += dy * self.cfg.feedforward
        self._fed_shots = total_shots

    def reset(self) -> None:
        self._ff_x = self._ff_y = self._i_x = self._i_y = 0.0
        self._prev_err = None
        self._d = (0.0, 0.0)
        self._out = (0.0, 0.0)
        self._carry = (0.0, 0.0)
        self._backlog = (0.0, 0.0)
        self._fed_shots = 0

    # ---- 每帧 -----------------------------------------------------
    def update(self, dt: float, err: tuple[float, float]) -> tuple[int, int]:
        """err 为目标相对准星的偏移（触摸像素等价值）；返回本帧要发出的整数位移。"""
        cfg = self.cfg
        dt = max(dt, 1e-3)
        ex, ey = err

        # 前馈：把这一帧里新增发数对应的模式一次性抵掉
        want_x, want_y = self._ff_x, self._ff_y
        self._ff_x = self._ff_y = 0.0

        if self._prev_err is not None:
            raw_x = (ex - self._prev_err[0]) / dt
            raw_y = (ey - self._prev_err[1]) / dt
            a = cfg.d_filter
            self._d = (a * self._d[0] + (1 - a) * raw_x, a * self._d[1] + (1 - a) * raw_y)
        self._prev_err = (ex, ey)
        dex, dey = self._d

        # 反馈：死区内不再追残差，避免噪声驱动的抖动；前馈照常执行
        if math.hypot(ex, ey) >= cfg.deadzone:
            want_x += cfg.kp * ex + cfg.kd * dex + self._i_x
            want_y += cfg.kp * ey + cfg.kd * dey + self._i_y
            self._i_x = _clamp(self._i_x + cfg.ki * ex * dt, cfg.integral_limit)
            self._i_y = _clamp(self._i_y + cfg.ki * ey * dt, cfg.integral_limit)

        # 限速不能「丢弃」需求，否则一次大位移会被静默吃掉；
        # 先入待办池，每帧最多取 cap 出来。
        cap = cfg.max_speed * dt
        self._backlog = (self._backlog[0] + want_x, self._backlog[1] + want_y)
        bx, by = self._backlog
        bmag = math.hypot(bx, by)
        if bmag > cap:
            bx, by = bx / bmag * cap, by / bmag * cap
        self._backlog = (self._backlog[0] - bx, self._backlog[1] - by)

        # 一阶低通：输出不是本帧理想值，而是朝它走一步。系数 <1 时总量守恒。
        a = cfg.smooth
        sx = a * self._out[0] + (1 - a) * bx
        sy = a * self._out[1] + (1 - a) * by
        self._out = (sx, sy)

        # 亚像素进位：真实通道只吃整数像素，余量留到下一帧
        self._carry = (self._carry[0] + sx, self._carry[1] + sy)
        nx, ny = int(round(self._carry[0])), int(round(self._carry[1]))
        self._carry = (self._carry[0] - nx, self._carry[1] - ny)
        return nx, ny


def _clamp(v: float, limit: float) -> float:
    return max(-limit, min(limit, v))
