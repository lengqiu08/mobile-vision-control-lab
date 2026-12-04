"""E 段：把谱面画成画面。

渲染的关键约束只有一条：**判定线附近必须是可测的**。所以

* 音符是纯色高亮块，背景压暗，接收器（判定线）用低饱和灰，检测器不会把它当音符；
* 音符的下沿就是判定边沿——落到判定线那一刻 = 该按的时刻，检测端和渲染端要一致；
* 同一 lane 上的音符在竖直方向天然分离，检测器可以用「竖直连续段」切出每一个音符。
"""

from __future__ import annotations

from .chart import Chart

BG_TOP = (10, 12, 18)
BG_BOTTOM = (18, 21, 30)
LANE_LINE = (34, 39, 52)
JUDGE_LINE = (70, 78, 96)
RECEPTOR = (58, 64, 80)
NOTE_COLORS = [
    (255, 209, 102),
    (255, 138, 92),
    (122, 219, 255),
    (196, 155, 255),
    (255, 122, 168),
    (140, 240, 180),
    (240, 240, 160),
]


class Field:
    def __init__(
        self,
        width: int = 320,
        height: int = 240,
        lanes: int = 4,
        judge_y: int = 208,
        note_h: int = 14,
    ) -> None:
        self.width = width
        self.height = height
        self.lanes = lanes
        self.judge_y = judge_y
        self.note_h = note_h
        self.lane_w = width / lanes
        self._bg: bytes | None = None

    def lane_x(self, lane: int) -> tuple[int, int]:
        x0 = int(round(lane * self.lane_w)) + 2
        x1 = int(round((lane + 1) * self.lane_w)) - 2
        return x0, x1

    def lane_of(self, x: float) -> int:
        return min(self.lanes - 1, max(0, int(x // self.lane_w)))

    def note_bottom(self, t: float, t_hit: float, scroll: float) -> float:
        """t 时刻，命中时刻为 t_hit 的音符下沿在屏幕上的 y。"""
        return self.judge_y + scroll * (t - t_hit)

    def _background(self) -> bytes:
        """静态层（渐变底 + lane 线 + 判定线 + 接收器）只算一次。

        逐像素画 23 万像素 × 每帧在纯 Python 下太慢；背景缓存后每帧只是一次
        bytes 拷贝 + 若干个音符矩形的绘制，帧开销从 ~80ms 降到 ~1ms。
        """
        if self._bg is not None:
            return self._bg
        w, h = self.width, self.height
        buf = bytearray(w * h * 3)
        for y in range(h):
            k = y / max(1, h - 1)
            r = int(BG_TOP[0] + (BG_BOTTOM[0] - BG_TOP[0]) * k)
            g = int(BG_TOP[1] + (BG_BOTTOM[1] - BG_TOP[1]) * k)
            b = int(BG_TOP[2] + (BG_BOTTOM[2] - BG_TOP[2]) * k)
            row = y * w * 3
            for x in range(w):
                i = row + x * 3
                buf[i], buf[i + 1], buf[i + 2] = r, g, b
        for lane in range(1, self.lanes):
            x = int(round(lane * self.lane_w))
            for y in range(h):
                i = (y * w + x) * 3
                buf[i], buf[i + 1], buf[i + 2] = LANE_LINE
        for y in (self.judge_y, self.judge_y + 1):
            for x in range(w):
                i = (y * w + x) * 3
                buf[i], buf[i + 1], buf[i + 2] = JUDGE_LINE
        for lane in range(self.lanes):
            x0, x1 = self.lane_x(lane)
            for y in range(self.judge_y - 3, self.judge_y + 8):
                for x in range(x0, x1):
                    i = (y * w + x) * 3
                    buf[i], buf[i + 1], buf[i + 2] = RECEPTOR
        self._bg = bytes(buf)
        return self._bg

    def render(self, chart: Chart, t: float, scroll: float = 620.0) -> bytes:
        w, h = self.width, self.height
        buf = bytearray(self._background())

        for note in chart.notes:
            color = NOTE_COLORS[note.lane % len(NOTE_COLORS)]
            if note.kind == "hold":
                top = self.note_bottom(t, note.t, scroll) - self.note_h
                bottom = self.note_bottom(t, note.end(), scroll)
            else:
                bottom = self.note_bottom(t, note.t, scroll)
                top = bottom - self.note_h
            y0, y1 = int(max(0, top)), int(min(h - 1, bottom))
            if y1 < y0:
                continue
            x0, x1 = self.lane_x(note.lane)
            for y in range(y0, y1 + 1):
                row = y * w * 3
                for x in range(x0, x1):
                    i = row + x * 3
                    buf[i], buf[i + 1], buf[i + 2] = color
        return bytes(buf)
