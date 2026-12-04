"""E 段：音符检测。

和射击那边最大的不同：这里不需要「目标在哪」，需要的是**每个音符到判定线还有多远**。
所以输出不是框的中心，而是**下沿 y**——下沿压到判定线的那一刻就是该按的时刻。

做法：逐 lane 取该 lane 的像素列，按行判断「这一行是否有亮色」，再把连续的亮行
切成一个音符。同 lane 的音符在竖直方向天然分离，切分不需要额外聚类。
"""

from __future__ import annotations

from dataclasses import dataclass

from .render import Field


@dataclass
class NoteBlob:
    lane: int
    y_top: float
    y_bottom: float
    height: float
    lane_x0: int
    lane_x1: int


def _is_note_pixel(r: int, g: int, b: int) -> bool:
    hi = max(r, g, b)
    lo = min(r, g, b)
    return hi >= 170 and hi - lo >= 35


def detect_notes(
    rgb: bytes | bytearray, width: int, height: int, field: Field, min_rows: int = 3
) -> list[NoteBlob]:
    """返回当前帧所有可见音符（按 lane、下沿排序）。"""
    out: list[NoteBlob] = []
    for lane in range(field.lanes):
        x0, x1 = field.lane_x(lane)
        if x1 <= x0:
            continue
        mid = (x0 + x1) // 2
        rows: list[bool] = []
        for y in range(height):
            base = (y * width + mid) * 3
            r, g, b = rgb[base], rgb[base + 1], rgb[base + 2]
            probe = _is_note_pixel(r, g, b)
            if not probe and mid - 2 >= x0:
                base2 = (y * width + (mid - 2)) * 3
                probe = _is_note_pixel(rgb[base2], rgb[base2 + 1], rgb[base2 + 2])
            rows.append(probe)

        y = 0
        while y < height:
            if not rows[y]:
                y += 1
                continue
            start = y
            while y < height and rows[y]:
                y += 1
            if y - start >= min_rows:
                out.append(
                    NoteBlob(
                        lane=lane,
                        y_top=float(start),
                        y_bottom=float(y - 1),
                        height=float(y - start),
                        lane_x0=x0,
                        lane_x1=x1,
                    )
                )
    return out


def dominant_lane_pixels(rgb: bytes | bytearray, width: int, field: Field) -> list[int]:
    """每个 lane 的亮像素总数，用于快速判断「画面上有没有音符」。"""
    counts = [0] * field.lanes
    for lane in range(field.lanes):
        x0, x1 = field.lane_x(lane)
        for x in range(x0, x1, 2):
            for y in range(0, field.height, 3):
                base = (y * width + x) * 3
                if _is_note_pixel(rgb[base], rgb[base + 1], rgb[base + 2]):
                    counts[lane] += 1
    return counts
