"""E 段：下落式音游的谱面模型。

为什么单独建一个包：射击的闭环是「持续跟踪 + 平滑修正」，音游是
「离散事件 + 严格时序」。两者共用检测与注入，但决策层完全不同——
用 PID 去打音游会得到一堆 GREAT，因为 PID 是追误差，音游要的是**预测**。

坐标约定：`t` 为秒，`lane` 从 0 开始（4K 是 0-3，7K 是 0-6）。
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field


@dataclass
class Note:
    lane: int
    t: float
    kind: str = "tap"  # tap | hold
    dur: float = 0.0

    def end(self) -> float:
        return self.t + self.dur


@dataclass
class Chart:
    bpm: float = 150.0
    lanes: int = 4
    notes: list[Note] = field(default_factory=list)
    title: str = "generated"

    def __post_init__(self) -> None:
        self.notes.sort(key=lambda n: (n.t, n.lane))

    @property
    def duration(self) -> float:
        return max((n.end() for n in self.notes), default=0.0)

    def at(self, t: float, window: float = 0.0) -> list[Note]:
        return [n for n in self.notes if t - window <= n.t <= t + window]

    def to_json(self) -> str:
        return json.dumps(
            {
                "title": self.title,
                "bpm": self.bpm,
                "lanes": self.lanes,
                "notes": [asdict(n) for n in self.notes],
            },
            ensure_ascii=False,
            indent=2,
        )

    @classmethod
    def from_json(cls, raw: str) -> "Chart":
        d = json.loads(raw)
        notes = [Note(**n) for n in d.get("notes", [])]
        return cls(bpm=d.get("bpm", 150.0), lanes=d.get("lanes", 4), notes=notes, title=d.get("title", ""))


def generate(
    bpm: float = 150.0,
    bars: int = 8,
    lanes: int = 4,
    density: float = 0.55,
    seed: int = 3,
    start: float = 1.2,
) -> Chart:
    """生成一段可复现的 4K/7K 谱面。

    density 是每个十六分音符位置上出音符的概率；同一拍上最多两个音，
    模拟真实谱面的「单键 + 偶尔双押」。
    """
    rng = random.Random(seed)
    beat = 60.0 / bpm
    step = beat / 4  # 十六分
    notes: list[Note] = []
    n_steps = int(bars * 4 * 4)
    for i in range(n_steps):
        t = start + i * step
        if rng.random() > density:
            continue
        lane = rng.randrange(lanes)
        notes.append(Note(lane, round(t, 4)))
        # 双押：只在正拍/半拍上出现，且概率低
        if i % 4 == 0 and rng.random() < 0.12:
            other = (lane + rng.randrange(1, lanes)) % lanes
            notes.append(Note(other, round(t, 4)))
    return Chart(bpm=bpm, lanes=lanes, notes=notes, title=f"gen-{lanes}k-{bpm}bpm")
