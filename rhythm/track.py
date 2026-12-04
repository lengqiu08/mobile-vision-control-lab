"""E 段：跨帧跟踪 + 下落速度标定。

音游 bot 真正的难点在这：**你不知道谱面的下落速度**。游戏里那个「速度」滑条
是玩家设置，不同设备、不同模式都不一样，而它直接决定「这个音符还有多少秒到线」。

所以跟踪器做三件事：

1. 用同一音符在两帧之间的位移估速度（中位数，抗抖动）；
2. 用速度把「屏幕位置」换算成「剩余时间」；
3. 给每个音符维护一个不断修正的 `t_hit`。

冷启动时速度是猜的，几帧之后收敛——这也正是真机上要做的标定过程。
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .detect import NoteBlob
from .render import Field


@dataclass
class Track:
    tid: int
    lane: int
    t_hit: float
    y: float
    last_t: float
    matched: int = 1
    alive: bool = True


class Tracker:
    def __init__(
        self,
        field: Field,
        scroll_init: float = 600.0,
        tolerance: float = 26.0,
        max_samples: int = 40,
    ) -> None:
        self.field = field
        self.scroll = float(scroll_init)
        self.scroll_init = float(scroll_init)
        self.tolerance = tolerance
        self.max_samples = max_samples
        self.tracks: list[Track] = []
        self._next_id = 1
        self._v_samples: list[float] = []

    @property
    def calibrated(self) -> bool:
        return len(self._v_samples) >= 3

    def update(self, t: float, blobs: list[NoteBlob]) -> list[Track]:
        pairs: list[tuple[float, NoteBlob, Track]] = []
        for b in blobs:
            pred_best = None
            for tr in self.tracks:
                if not tr.alive or tr.lane != b.lane:
                    continue
                pred_y = self.field.judge_y + self.scroll * (t - tr.t_hit)
                d = abs(pred_y - b.y_bottom)
                if d <= self.tolerance and (pred_best is None or d < pred_best[0]):
                    pred_best = (d, tr)
            if pred_best is not None:
                pairs.append((pred_best[0], b, pred_best[1]))

        pairs.sort(key=lambda p: p[0])
        used_blobs: set[int] = set()
        used_tracks: set[int] = set()
        for _, blob, tr in pairs:
            if id(blob) in used_blobs or id(tr) in used_tracks:
                continue
            used_blobs.add(id(blob))
            used_tracks.add(id(tr))
            dt = t - tr.last_t
            if dt > 1e-6:
                v = (blob.y_bottom - tr.y) / dt
                if 20.0 < v < 8000.0:
                    self._v_samples.append(v)
                    if len(self._v_samples) > self.max_samples:
                        self._v_samples.pop(0)
                    self.scroll = statistics.median(self._v_samples)
            tr.y = blob.y_bottom
            tr.last_t = t
            tr.t_hit = t + (self.field.judge_y - blob.y_bottom) / self.scroll
            tr.matched += 1

        for b in blobs:
            if id(b) in used_blobs:
                continue
            self.tracks.append(
                Track(
                    tid=self._next_id,
                    lane=b.lane,
                    t_hit=t + (self.field.judge_y - b.y_bottom) / self.scroll,
                    y=b.y_bottom,
                    last_t=t,
                )
            )
            self._next_id += 1

        for tr in self.tracks:
            if tr.t_hit < t - 0.35:
                tr.alive = False
        self.tracks = [tr for tr in self.tracks if tr.alive]
        return self.tracks
