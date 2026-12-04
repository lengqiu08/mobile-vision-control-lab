"""自建靶场：一个完全由本仓库控制的合成画面源。

闭环实验里，被瞄准的对象必须是**我们自己的**东西，否则这个仓库就变成了
对着别人游戏画面做注入的工具。所以 C 段（闭环演示）的靶场在这里用代码画出来，
每一帧的颜色、位置都由 `RangeWorld` 决定，可复现、可判定、无外部依赖。

画面刻意做成低分辨率（默认 320x180）并带明确的高饱和目标色，
这样即使没有 GPU、没有 onnxruntime，纯 Python 也能在几十毫秒内跑完一帧检测。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

BG = (16, 18, 24)
GRID = (28, 32, 42)
TARGET_BODY = (242, 92, 40)
TARGET_CORE = (255, 235, 220)
TARGET_RING = (255, 170, 90)
HIT_FLASH = (80, 230, 140)
CROSSHAIR = (200, 210, 225)


@dataclass
class Target:
    x: float
    y: float
    vx: float
    vy: float
    r: float = 9.0
    alive: bool = True


@dataclass
class RangeWorld:
    """确定性靶场：同 seed + 同操作序列 ⇒ 同结果。"""

    width: int = 320
    height: int = 180
    seed: int = 7
    n_targets: int = 3
    crosshair: tuple[float, float] = field(default_factory=lambda: (160.0, 110.0))
    targets: list[Target] = field(default_factory=list)
    hits: int = 0
    shots: int = 0
    _rng: random.Random = field(default_factory=lambda: random.Random(0))

    def __post_init__(self) -> None:
        self.reset(self.seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)
        self.hits = 0
        self.shots = 0
        self.targets = []
        for i in range(self.n_targets):
            self.targets.append(
                Target(
                    x=self._rng.uniform(30, self.width - 30),
                    y=self._rng.uniform(28, self.height - 28),
                    vx=self._rng.choice((-1, 1)) * self._rng.uniform(18, 46),
                    vy=self._rng.choice((-1, 1)) * self._rng.uniform(12, 34),
                    r=self._rng.uniform(7.5, 10.5),
                )
            )

    # ---- 世界推进 -------------------------------------------------
    def step(self, dt: float) -> None:
        for t in self.targets:
            t.x += t.vx * dt
            t.y += t.vy * dt
            if t.x < t.r or t.x > self.width - t.r:
                t.vx = -t.vx
                t.x = min(max(t.x, t.r), self.width - t.r)
            if t.y < t.r or t.y > self.height - t.r:
                t.vy = -t.vy
                t.y = min(max(t.y, t.r), self.height - t.r)

    def shift(self, dx: float, dy: float) -> None:
        """整体平移目标，等价于「相机转动」——闭环里的抗扰动项就靠它注入。"""
        for t in self.targets:
            t.x = min(max(t.x + dx, t.r), self.width - t.r)
            t.y = min(max(t.y + dy, t.r), self.height - t.r)

    def hit(self, x: float, y: float) -> bool:
        """判定一次射击，返回是否命中；命中后该靶短暂消失再重生成。"""
        self.shots += 1
        best = None
        for t in self.targets:
            d2 = (t.x - x) ** 2 + (t.y - y) ** 2
            if d2 <= (t.r + 1.5) ** 2 and (best is None or d2 < best[0]):
                best = (d2, t)
        if best is None:
            return False
        self.hits += 1
        t = best[1]
        t.x = self._rng.uniform(30, self.width - 30)
        t.y = self._rng.uniform(28, self.height - 28)
        return True

    # ---- 渲染 -----------------------------------------------------
    def render(self) -> bytes:
        w, h = self.width, self.height
        buf = bytearray(b"\x00" * (w * h * 3))

        # 背景 + 每 20px 一条暗网格，给检测器一点非均匀背景
        for y in range(h):
            row = y * w * 3
            grid_row = y % 20 == 0
            for x in range(w):
                i = row + x * 3
                if grid_row or x % 20 == 0:
                    buf[i], buf[i + 1], buf[i + 2] = GRID
                else:
                    # 轻微纵向渐变压暗，避免整屏纯色
                    k = 1.0 - 0.25 * (y / h)
                    buf[i] = int(BG[0] * k)
                    buf[i + 1] = int(BG[1] * k)
                    buf[i + 2] = int(BG[2] * k)

        for t in self.targets:
            self._circle(buf, t.x, t.y, t.r + 2.5, TARGET_RING)
            self._circle(buf, t.x, t.y, t.r, TARGET_BODY)
            self._circle(buf, t.x, t.y, t.r * 0.45, TARGET_CORE)

        # 准星
        cx, cy = self.crosshair
        for d in range(-10, 11):
            if abs(d) <= 2:
                continue
            self._px(buf, cx + d, cy, CROSSHAIR)
            self._px(buf, cx, cy + d, CROSSHAIR)
        # HUD 进度条
        if self.shots:
            frac = self.hits / self.shots
            bar = int((w - 20) * frac)
            for y in range(h - 8, h - 4):
                for x in range(10, 10 + bar):
                    i = (y * w + x) * 3
                    buf[i], buf[i + 1], buf[i + 2] = HIT_FLASH
        return bytes(buf)

    def _px(self, buf: bytearray, x: float, y: float, color: tuple[int, int, int]) -> None:
        xi, yi = int(x), int(y)
        if 0 <= xi < self.width and 0 <= yi < self.height:
            i = (yi * self.width + xi) * 3
            buf[i], buf[i + 1], buf[i + 2] = color

    def _circle(
        self, buf: bytearray, cx: float, cy: float, r: float, color: tuple[int, int, int]
    ) -> None:
        r2 = r * r
        x0, x1 = max(0, int(cx - r)), min(self.width - 1, int(cx + r) + 1)
        y0, y1 = max(0, int(cy - r)), min(self.height - 1, int(cy + r) + 1)
        for y in range(y0, y1 + 1):
            dy = y - cy
            base = y * self.width * 3
            for x in range(x0, x1 + 1):
                dx = x - cx
                if dx * dx + dy * dy <= r2:
                    i = base + x * 3
                    buf[i], buf[i + 1], buf[i + 2] = color
