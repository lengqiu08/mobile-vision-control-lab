"""B 段：离线闭环仿真。

真机上做参数对比很贵：一梭子打歪了要重开、延迟没法单独调、噪声不可复现。
所以把武器与链路建成一个确定性的状态机，同一个 seed 跑出同一组曲线。

仿真里只有三个物理量：

1. 每发的后坐力位移 `pattern[i]`（触摸像素）
2. 一条感知链路延迟 `latency`（毫秒）——**这是最容易被忽略、又最致命的一项**
3. 检测噪声 / 偶发漏检

控制器只能看到「延迟之后、带噪声」的误差，这正是真实链路的约束。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .control import ControllerConfig, RecoilController, RecoilPattern


def ak_pattern(n: int = 30, up: float = 3.2, ramp: float = 0.28) -> RecoilPattern:
    """一条「典型自动步枪」的后坐力模式：纵向逐发加重，横向缓慢摆动。"""
    steps = []
    for i in range(n):
        y = up + ramp * i
        x = 1.6 * math.sin(i * 0.55) + 0.5 * math.sin(i * 1.7 + 0.9)
        steps.append((x, y))
    return RecoilPattern(steps)


@dataclass
class SimConfig:
    fps: float = 60.0
    fire_s: float = 1.6
    post_s: float = 0.5
    rpm: int = 640
    latency_ms: float = 16.0
    noise_px: float = 0.35
    dropout: float = 0.015
    warmup_s: float = 0.1
    compensation: bool = True
    pattern: RecoilPattern = field(default_factory=ak_pattern)
    seed: int = 11


@dataclass
class SimResult:
    t: list[float]
    err: list[float]
    cmd: list[float]
    shots: int
    metrics: dict

    @property
    def max_abs(self) -> float:
        return max((abs(e) for e in self.err), default=0.0)

    def series(self) -> dict:
        return {"t": self.t, "err": self.err, "cmd": self.cmd, **self.metrics}


def run_sim(cfg: SimConfig | None = None, ctrl_cfg: ControllerConfig | None = None) -> SimResult:
    """跑一梭子。开火窗口 = [warmup, warmup+fire_s]，之后留 post_s 观察收敛。"""
    cfg = cfg or SimConfig()
    rng = random.Random(cfg.seed)
    dt = 1.0 / cfg.fps
    fire_interval = 60.0 / cfg.rpm
    n_shots = max(1, int(cfg.fire_s / fire_interval))
    total_s = cfg.warmup_s + cfg.fire_s + cfg.post_s
    n_frames = int(total_s * cfg.fps)
    lag_frames = int(round(cfg.latency_ms / 1000.0 * cfg.fps))

    ctrl = RecoilController(cfg.pattern if cfg.compensation else RecoilPattern([]), ctrl_cfg)
    err = 0.0
    shots = 0
    history_err: list[float] = []
    t_series: list[float] = []
    cmd_series: list[float] = []
    last_shot_t = cfg.warmup_s

    for k in range(n_frames):
        t = k * dt
        while shots < n_shots and cfg.warmup_s + shots * fire_interval <= t:
            err += cfg.pattern.step(shots)[1]
            shots += 1
            last_shot_t = cfg.warmup_s + shots * fire_interval

        ctrl.note_shots(shots)

        if lag_frames == 0:
            seen = err
        elif k - lag_frames >= 0:
            seen = history_err[k - lag_frames]
        else:
            seen = 0.0
        if rng.random() < cfg.dropout:
            seen = 0.0  # 漏检：这一帧等于没看见目标
        else:
            seen += rng.gauss(0.0, cfg.noise_px)

        cmd = ctrl.update(dt, (0.0, seen))[1]
        if cfg.compensation and t >= cfg.warmup_s:
            err -= float(cmd)
        else:
            cmd = 0
        history_err.append(err)
        t_series.append(t)
        cmd_series.append(float(cmd))

    metrics = evaluate(t_series, history_err, cmd_series, shots, last_shot_t, cfg.warmup_s)
    metrics["lag_frames"] = lag_frames
    metrics["latency_ms"] = round(lag_frames / cfg.fps * 1000.0, 1)
    return SimResult(t=t_series, err=history_err, cmd=cmd_series, shots=shots, metrics=metrics)


def evaluate(
    t: list[float],
    err: list[float],
    cmd: list[float],
    shots: int,
    last_shot_t: float,
    warmup_s: float,
) -> dict:
    active = [(tt, e) for tt, e in zip(t, err) if tt >= warmup_s]
    if not active:
        return {}
    vals = [e for _, e in active]
    n = len(vals)
    mean = sum(vals) / n
    rms = math.sqrt(sum(v * v for v in vals) / n)
    srt = sorted(abs(v) for v in vals)
    p95 = srt[min(n - 1, int(0.95 * n))]
    tol = 2.0
    last_exceed = None
    for i in range(len(t) - 1, -1, -1):
        if abs(err[i]) >= tol:
            last_exceed = t[i]
            break
    if last_exceed is None or last_exceed <= last_shot_t:
        settle = 0.0
    else:
        settle = last_exceed - last_shot_t
    jitter = 0.0
    if len(cmd) > 2:
        d2 = [cmd[i + 1] - cmd[i] for i in range(len(cmd) - 1)]
        m = sum(d2) / len(d2)
        jitter = math.sqrt(sum((d - m) ** 2 for d in d2) / len(d2))
    return {
        "mean_err": round(mean, 3),
        "rms_err": round(rms, 3),
        "p95_abs_err": round(p95, 3),
        "max_abs_err": round(max(abs(v) for v in vals), 3),
        "settle_s": None if settle is None else round(settle, 3),
        "cmd_jitter": round(jitter, 3),
        "shots": shots,
    }


def sweep_latency(
    latencies=(0, 8, 16, 33, 50, 66, 100), compensation: bool = True, fps: float = 60.0
) -> list[dict]:
    rows = []
    for ms in latencies:
        r = run_sim(
            SimConfig(latency_ms=ms, compensation=compensation, fps=fps, seed=11)
        )
        m = dict(r.metrics)
        m["latency_ms"] = ms
        m["effective_latency_ms"] = round(
            int(round(ms / 1000.0 * fps)) / fps * 1000.0, 1
        )
        m["compensation"] = compensation
        m["fps"] = fps
        rows.append(m)
    return rows


def sweep_fps(fps_list=(30, 60, 90, 120), latency_ms: float = 16.0) -> list[dict]:
    rows = []
    for fps in fps_list:
        r = run_sim(SimConfig(fps=fps, latency_ms=latency_ms, seed=11))
        m = dict(r.metrics)
        m.update({"fps": fps, "latency_ms": latency_ms})
        rows.append(m)
    return rows


def sweep_gain(
    latency_ms: float = 66.0, kps=(0.45, 0.3, 0.2, 0.12, 0.08, 0.05), fps: float = 60.0
) -> list[dict]:
    """固定高延迟，扫比例增益：延迟换不回来，只能用增益换稳定。"""
    from .control import ControllerConfig

    rows = []
    for kp in kps:
        r = run_sim(SimConfig(latency_ms=latency_ms, fps=fps, seed=11), ControllerConfig(kp=kp))
        m = dict(r.metrics)
        m["kp"] = kp
        rows.append(m)
    return rows


def find_instability_threshold(step_ms: float = 4.0, span_ms: float = 140.0) -> dict:
    """扫出「闭环比不补偿还差」的起点。

    这条线比任何一组绝对值都重要：超过它，加控制器是在制造抖动，不是在压枪。
    """
    base = run_sim(SimConfig(compensation=False)).metrics["rms_err"]
    ms = 0.0
    while ms <= span_ms:
        r = run_sim(SimConfig(latency_ms=ms, compensation=True))
        if r.metrics["rms_err"] > base:
            return {"threshold_ms": ms, "rms_err": r.metrics["rms_err"], "baseline_rms": base}
        ms += step_ms
    return {"threshold_ms": None, "baseline_rms": base}
