"""A 段：设备访问层。

本仓库不假设你有 root，也不假设特定的调试通道。抓屏与注入都抽象成
「一个能拿到帧的源」和「一个能发出触摸的汇」，具体实现三选一：

* `BridgeSource` / `BridgeInjector` —— DSHA 风格的本地 HTTP 桥（`/app/ui/*`）。
  无需 adb，坐标动作靠一次性的 observationId 凭据，天然是「看一帧、动一次」。
* `AdbSource` / `AdbInjector` —— `adb exec-out screencap -p` 与 `adb shell input`。
  最通用，但每次调用都是进程级开销，实测延迟见 docs/results.md。
* 内存里的 `SyntheticSource` / `NullInjector` —— CI 与仿真用。

统一接口让上层闭环代码完全不关心走的是哪条通道：

    src.read() -> (w, h, rgb)
    inj.tap(x, y) 
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass

from . import png as pnglib


# ---------------------------------------------------------------- 桥


class BridgeError(RuntimeError):
    pass


class Bridge:
    """DSHA 3091 桥的最小客户端。

    凭据放在 `~/.dsh/.bridge_headers`（由宿主写入），不写进 URL。
    注意：本桥的坐标触控要求「先截图拿 observationId、30 秒内用一次」，
    所以 `tap` 每次都会重置一个新鲜观察，这既是约束也是安全边界。
    """

    def __init__(
        self,
        base: str = "http://127.0.0.1:3091",
        headers_path: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.headers_path = headers_path or os.path.expanduser("~/.dsh/.bridge_headers")
        self._headers = self._load_headers()

    def _load_headers(self) -> dict[str, str]:
        if not os.path.exists(self.headers_path):
            return {}
        raw = open(self.headers_path, "r", encoding="utf-8").read()
        out: dict[str, str] = {}
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
        return out

    def call(self, path: str, params: dict | None = None) -> dict:
        url = f"{self.base}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers=self._headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read()
        except Exception as exc:  # 网络/权限/服务未起
            raise BridgeError(f"{path}: {exc}") from exc
        try:
            payload = json.loads(body.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise BridgeError(f"{path}: 返回不是 JSON") from exc
        if isinstance(payload, dict) and "result" in payload and isinstance(payload["result"], str):
            try:
                return json.loads(payload["result"])
            except json.JSONDecodeError:
                return {"raw": payload["result"]}
        return payload

    def device(self) -> dict:
        return self.call("/app/device")

    def screenshot(self) -> dict:
        """返回 {observationId, width, height, rgb|None}。

        本仓库只关心能不能拿到像素；拿不到时把桥给的错误码原样抛回去，
        不做重试、不换通道兜底。
        """
        data = self.call("/app/ui/screenshot")
        if data.get("ok") is False or data.get("error"):
            raise BridgeError(str(data.get("error") or data.get("code") or data))
        rgb = None
        for key in ("image", "png", "imageBase64", "data"):
            if isinstance(data.get(key), str) and len(data[key]) > 64:
                try:
                    blob = base64.b64decode(data[key])
                    if blob.startswith(b"\x89PNG"):
                        _, _, rgb = pnglib.read_png(blob, stride=int(data.get("stride", 1)))
                except Exception:
                    rgb = None
                break
        return data if rgb is None else {**data, "rgb": rgb}

    def swipe(self, observation_id: str, dx: int, dy: int, origin: tuple[int, int] = (540, 1200)) -> dict:
        x0, y0 = origin
        return self.call(
            "/app/ui/swipe",
            {
                "x1": x0,
                "y1": y0,
                "x2": x0 + int(dx),
                "y2": y0 + int(dy),
                "ms": 40,
                "observationId": observation_id,
                "observe": 0,
            },
        )

    def tap(self, observation_id: str, x: int, y: int) -> dict:
        return self.call(
            "/app/ui/tap",
            {"x": int(x), "y": int(y), "observationId": observation_id, "observe": 0},
        )


# ---------------------------------------------------------------- 源与汇


@dataclass
class Frame:
    width: int
    height: int
    rgb: bytes
    observation_id: str | None = None


class SyntheticSource:
    """内存帧源：把 `RangeWorld` 包装成和真机一样的接口。"""

    name = "synthetic"

    def __init__(self, world) -> None:
        self.world = world

    def read(self) -> Frame:
        rgb = self.world.render()
        return Frame(self.world.width, self.world.height, rgb)


class BridgeSource:
    name = "bridge"

    def __init__(self, bridge: Bridge, stride: int = 4) -> None:
        self.bridge = bridge
        self.stride = stride

    def read(self) -> Frame:
        data = self.bridge.screenshot()
        rgb = data.get("rgb")
        if rgb is None:
            raise BridgeError("截图未返回可解码像素")
        w, h = data.get("width"), data.get("height")
        return Frame(int(w or 0), int(h or 0), rgb, data.get("observationId"))


class AdbSource:
    name = "adb"

    def __init__(self, adb: str = "adb", serial: str | None = None, stride: int = 2) -> None:
        self.adb = adb
        self.serial = serial
        self.stride = stride

    def _cmd(self, *args: str) -> list[str]:
        base = [self.adb]
        if self.serial:
            base += ["-s", self.serial]
        return base + list(args)

    def read(self) -> Frame:
        out = subprocess.run(
            self._cmd("exec-out", "screencap", "-p"), capture_output=True, timeout=10
        )
        if out.returncode != 0 or not out.stdout.startswith(b"\x89PNG"):
            raise RuntimeError(f"screencap 失败: {out.stderr[:200]!r}")
        w, h, rgb = pnglib.read_png(out.stdout, stride=self.stride)
        return Frame(w, h, rgb)


class NullInjector:
    """只记录不注入。CI、纯仿真、以及「先看数据再决定」的场合都用它。"""

    name = "null"

    def __init__(self) -> None:
        self.taps: list[tuple[float, int, int]] = []
        self.moves: list[tuple[float, int, int]] = []

    def tap(self, x: int, y: int, observation_id: str | None = None) -> None:
        self.taps.append((time.time(), int(x), int(y)))

    def move(self, dx: int, dy: int, observation_id: str | None = None) -> None:
        self.moves.append((time.time(), int(dx), int(dy)))


class BridgeInjector:
    name = "bridge"

    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge

    def tap(self, x: int, y: int, observation_id: str | None = None) -> None:
        if observation_id is None:
            raise BridgeError("桥接注入需要同一帧的 observationId，不能凭记忆点")
        self.bridge.tap(observation_id, x, y)

    def move(self, dx: int, dy: int, observation_id: str | None = None) -> None:
        if observation_id is None:
            raise BridgeError("桥接注入需要同一帧的 observationId，不能凭记忆点")
        self.bridge.swipe(observation_id, dx, dy)


class AdbInjector:
    name = "adb"

    def __init__(self, adb: str = "adb", serial: str | None = None) -> None:
        self.adb = adb
        self.serial = serial

    def tap(self, x: int, y: int, observation_id: str | None = None) -> None:
        base = [self.adb] + (["-s", self.serial] if self.serial else [])
        subprocess.run(
            base + ["shell", "input", "tap", str(int(x)), str(int(y))],
            capture_output=True,
            timeout=10,
        )

    def move(self, dx: int, dy: int, observation_id: str | None = None) -> None:
        """从屏幕中心向 (dx, dy) 拖一段，等价于一次视角修正。"""
        base = [self.adb] + (["-s", self.serial] if self.serial else [])
        x0, y0 = 540, 1200
        subprocess.run(
            base
            + [
                "shell", "input", "swipe",
                str(x0), str(y0), str(x0 + int(dx)), str(y0 + int(dy)), "40",
            ],
            capture_output=True,
            timeout=10,
        )
