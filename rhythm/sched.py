"""E 段：判定窗口与调度。

两个概念要分开：

* **判定窗口**决定一次点击算 PERFECT 还是 MISS——这是游戏的规则，我们只是复刻它；
* **调度**决定什么时候发点击——这是 bot 的策略，核心是 `lead`（提前量）。

`lead` 必须等于「按下到游戏收到事件」的延迟，否则系统性地偏晚。
真机上这个数只能实测（`lvc.bench` 就是干这个的），所以它是配置项而不是常量。
"""

from __future__ import annotations

from dataclasses import dataclass

from .track import Track


@dataclass(frozen=True)
class Windows:
    """判定窗口（秒）。默认值按常见下落式音游的量级取，接入具体游戏时以实测为准。"""

    perfect: float = 0.025
    great: float = 0.050
    good: float = 0.080
    bad: float = 0.110

    @property
    def miss(self) -> float:
        return self.bad


WEIGHTS = {"PERFECT": 1.0, "GREAT": 0.8, "GOOD": 0.5, "BAD": 0.2, "MISS": 0.0}


def judge(offset: float, w: Windows | None = None) -> str:
    """offset = 实际点击时刻 - 谱面音符时刻（秒，带符号）。"""
    w = w or Windows()
    a = abs(offset)
    if a <= w.perfect:
        return "PERFECT"
    if a <= w.great:
        return "GREAT"
    if a <= w.good:
        return "GOOD"
    if a <= w.bad:
        return "BAD"
    return "MISS"


@dataclass
class Tap:
    lane: int
    note_t: float  # 跟踪器给出的命中时刻估计
    issued_at: float


class Scheduler:
    def __init__(
        self,
        lead: float = 0.0,
        windows: Windows | None = None,
        frame: float = 1 / 60,
    ) -> None:
        self.lead = lead
        self.windows = windows or Windows()
        self.frame = frame
        self._sent: set[int] = set()

    def poll(self, now: float, tracks: list[Track]) -> list[Tap]:
        """每帧调用一次：返回本帧应当发出的点击。"""
        out: list[Tap] = []
        horizon = now + self.frame * 0.5
        for tr in tracks:
            if tr.tid in self._sent:
                continue
            due = tr.t_hit - self.lead
            if due > horizon:
                continue
            if now - tr.t_hit > self.windows.bad:
                # 已经过了可判定的窗口，不再补发（补发只会变成误触）
                self._sent.add(tr.tid)
                continue
            self._sent.add(tr.tid)
            out.append(Tap(lane=tr.lane, note_t=tr.t_hit, issued_at=now))
        return out
