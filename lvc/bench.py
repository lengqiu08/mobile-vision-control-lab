"""A 段：延迟基准。

链路里能被独立测量的只有两段，其余都是它们的组合：

* 抓屏：拿到一帧要多久
* 注入：发出一次触摸要多久
* 看—动：一次「看见 → 动作」的往返（桥接通道下这必须是一个原子对，
  因为 observationId 一次性，抓一帧才能点一次）

统计只报 p50 / p95，不报平均：延迟分布是长尾的，均值会把长尾藏起来，
而卡顿的恰恰是长尾。
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field


def measure(fn, n: int = 20, warmup: int = 2) -> list[float]:
    """返回每次调用的耗时（毫秒）。warmup 次不计入。"""
    out: list[float] = []
    for i in range(n + warmup):
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            out.append(dt)
    return out


def summarise(samples: list[float]) -> dict:
    if not samples:
        return {"n": 0}
    s = sorted(samples)
    return {
        "n": len(s),
        "mean_ms": round(statistics.fmean(s), 2),
        "p50_ms": round(s[len(s) // 2], 2),
        "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
    }


@dataclass
class BenchReport:
    mode: str
    capture: dict = field(default_factory=dict)
    inject: dict = field(default_factory=dict)
    see_act: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "capture": self.capture,
            "inject": self.inject,
            "see_act": self.see_act,
            "notes": self.notes,
        }

    def to_markdown(self) -> str:
        rows = [
            "| 分段 | n | p50 | p95 | max |",
            "|---|---|---|---|---|",
        ]
        for name, st in (
            ("抓屏", self.capture),
            ("注入", self.inject),
            ("看→动（往返）", self.see_act),
        ):
            if st.get("n"):
                rows.append(
                    f"| {name} | {st['n']} | {st['p50_ms']} ms | {st['p95_ms']} ms | {st['max_ms']} ms |"
                )
        if self.notes:
            rows.append("")
            rows += [f"> {n}" for n in self.notes]
        return "\n".join(rows)


def bench_bridge(bridge, n: int = 15, x: int = 500, y: int = 500) -> BenchReport:
    """桥接通道：抓屏单独测；看→动因为 observationId 一次性，只能成对测。"""
    rep = BenchReport(mode="bridge")
    try:
        bridge.device()
    except Exception as exc:
        rep.notes.append(f"桥不可用：{exc}")
        return rep

    def one_shot() -> None:
        data = bridge.screenshot()
        obs = data.get("observationId")
        if not obs:
            raise RuntimeError("截图未返回 observationId")
        bridge.tap(obs, x, y)

    try:
        rep.capture = summarise(measure(bridge.screenshot, n))
    except Exception as exc:
        rep.notes.append(f"抓屏失败：{exc}")
        return rep
    try:
        rep.see_act = summarise(measure(one_shot, max(3, n // 2)))
    except Exception as exc:
        rep.notes.append(f"看→动失败：{exc}")
    return rep


def bench_adb(source, injector, n: int = 15, x: int = 500, y: int = 500) -> BenchReport:
    rep = BenchReport(mode="adb")
    try:
        rep.capture = summarise(measure(source.read, n))
    except Exception as exc:
        rep.notes.append(f"抓屏失败：{exc}")
        return rep
    try:
        rep.inject = summarise(measure(lambda: injector.tap(x, y), n))
    except Exception as exc:
        rep.notes.append(f"注入失败：{exc}")
    return rep


def write_report(rep: BenchReport, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rep.to_dict(), fh, ensure_ascii=False, indent=2)
