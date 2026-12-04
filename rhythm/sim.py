"""E 段：整条链路的离线仿真。

一帧一帧地走：渲染 → 检测 → 跟踪 → 调度 → 「注入」（带延迟和抖动）→ 判定。
真机与这里的差别只有渲染器和注入通道，决策部分完全相同。

这样就能回答一个很实际的问题：**这台设备的延迟，能打到什么评级。**
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .chart import Chart
from .detect import detect_notes
from .render import Field
from .sched import WEIGHTS, Scheduler, Windows, judge
from .track import Tracker


@dataclass
class SimConfig:
    fps: float = 60.0
    latency_ms: float = 0.0
    lead_ms: float | None = None  # None 表示自动用 latency 补偿
    jitter_ms: float = 0.0
    scroll: float = 620.0  # 画面真实下落速度
    scroll_init: float = 600.0  # 跟踪器的冷启动猜测
    drop_rate: float = 0.0  # 每帧漏检概率
    noise_px: float = 0.0  # 检测到的下沿抖动（像素）
    tail_s: float = 1.5


@dataclass
class RhythmResult:
    taps: list[tuple[int, float, float]] = field(default_factory=list)  # lane, note_t, actual
    grades: dict[str, int] = field(default_factory=dict)
    offsets: list[float] = field(default_factory=list)
    stray: int = 0
    notes: int = 0

    def metrics(self) -> dict:
        g = self.grades
        total = max(1, self.notes)
        acc = sum(WEIGHTS[k] * v for k, v in g.items() if k in WEIGHTS) / total
        offs = sorted(abs(o) for o in self.offsets)
        return {
            "notes": self.notes,
            "taps": len(self.taps),
            "stray_taps": self.stray,
            "accuracy": round(acc * 100, 2),
            "perfect": g.get("PERFECT", 0),
            "great": g.get("GREAT", 0),
            "good": g.get("GOOD", 0),
            "bad": g.get("BAD", 0),
            "miss": g.get("MISS", 0),
            "mean_abs_offset_ms": round(sum(offs) / len(offs) * 1000, 1) if offs else None,
            "p95_abs_offset_ms": round(offs[min(len(offs) - 1, int(0.95 * len(offs)))] * 1000, 1)
            if offs
            else None,
        }


def run(chart: Chart, cfg: SimConfig | None = None, field_: Field | None = None) -> RhythmResult:
    cfg = cfg or SimConfig()
    field_ = field_ or Field(lanes=chart.lanes)
    rng = random.Random(7)
    dt = 1.0 / cfg.fps
    lead = (cfg.latency_ms if cfg.lead_ms is None else cfg.lead_ms) / 1000.0

    tracker = Tracker(field_, scroll_init=cfg.scroll_init)
    sched = Scheduler(lead=lead, windows=Windows(), frame=dt)
    res = RhythmResult(notes=len(chart.notes))

    t = 0.0
    end = chart.duration + cfg.tail_s
    while t <= end:
        rgb = field_.render(chart, t, cfg.scroll)
        blobs = detect_notes(rgb, field_.width, field_.height, field_)
        if cfg.drop_rate > 0 or cfg.noise_px > 0:
            kept = []
            for b in blobs:
                if cfg.drop_rate and rng.random() < cfg.drop_rate:
                    continue
                if cfg.noise_px:
                    b.y_bottom += rng.uniform(-cfg.noise_px, cfg.noise_px)
                kept.append(b)
            blobs = kept
        tracks = tracker.update(t, blobs)
        for tap in sched.poll(t, tracks):
            actual = t + cfg.latency_ms / 1000.0
            if cfg.jitter_ms:
                actual += rng.gauss(0.0, cfg.jitter_ms / 1000.0)
            res.taps.append((tap.lane, tap.note_t, actual))
        t += dt

    _evaluate(chart, res)
    return res


def _evaluate(chart: Chart, res: RhythmResult) -> None:
    by_lane: dict[int, list[tuple[float, float, int]]] = {}
    for i, (lane, note_t, actual) in enumerate(res.taps):
        by_lane.setdefault(lane, []).append((actual, note_t, i))
    used: set[int] = set()

    for note in chart.notes:
        cands = by_lane.get(note.lane, [])
        best = None
        for actual, _pred, idx in cands:
            if idx in used:
                continue
            d = abs(actual - note.t)
            if d > 0.2:
                continue
            if best is None or d < best[0]:
                best = (d, idx, actual)
        if best is None:
            res.grades["MISS"] = res.grades.get("MISS", 0) + 1
            continue
        used.add(best[1])
        off = best[2] - note.t
        res.offsets.append(off)
        grade = judge(off)
        res.grades[grade] = res.grades.get(grade, 0) + 1

    res.stray = len(res.taps) - len(used)


def sweep_latency(
    chart: Chart | None = None, latencies=(0, 8, 16, 33, 50, 66), fps: float = 60.0
) -> list[dict]:
    chart = chart or _demo_chart()
    rows = []
    for ms in latencies:
        r = run(chart, SimConfig(fps=fps, latency_ms=ms))
        m = dict(r.metrics())
        m["latency_ms"] = ms
        rows.append(m)
    return rows


def sweep_lead(
    chart: Chart | None = None, latencies=(16, 33, 50, 66), lead_ms: float = 0.0
) -> list[dict]:
    """反例：不做提前量补偿会怎样（lead=0，延迟全部变成系统性偏差）。"""
    chart = chart or _demo_chart()
    rows = []
    for ms in latencies:
        r = run(chart, SimConfig(latency_ms=ms, lead_ms=lead_ms))
        m = dict(r.metrics())
        m["latency_ms"] = ms
        m["lead_ms"] = lead_ms
        rows.append(m)
    return rows


def sweep_fps(chart: Chart | None = None, fps_list=(30, 60, 90, 120), latency_ms: float = 16.0) -> list[dict]:
    """帧率决定「什么时候才看得见」，直接变成 ±半帧的时序抖动。"""
    chart = chart or _demo_chart()
    rows = []
    for fps in fps_list:
        r = run(chart, SimConfig(fps=fps, latency_ms=latency_ms))
        m = dict(r.metrics())
        m.update({"fps": fps, "latency_ms": latency_ms})
        rows.append(m)
    return rows


def sweep_jitter(chart: Chart | None = None, jitters=(0, 5, 10, 20, 35), latency_ms: float = 16.0) -> list[dict]:
    """抖动才是延迟里最贵的那部分：均值能补，方差补不了。"""
    chart = chart or _demo_chart()
    rows = []
    for j in jitters:
        r = run(chart, SimConfig(latency_ms=latency_ms, jitter_ms=j))
        m = dict(r.metrics())
        m.update({"jitter_ms": j, "latency_ms": latency_ms})
        rows.append(m)
    return rows


def _demo_chart() -> Chart:
    from .chart import generate

    return generate(bpm=143, bars=8, lanes=4, seed=3)
