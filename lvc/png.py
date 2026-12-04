"""极简 PNG 编解码，只依赖标准库。

覆盖范围按本实验台的实际需要裁剪：

* 读：8 bit、非隔行，颜色类型 0 / 2 / 4 / 6（灰度、RGB、灰度+α、RGBA）
* 写：8 bit RGB
* `stride` 抽样：1260x2712 的截图按 1/4 采样读出时，不必在内存里保留每个像素

不依赖 Pillow 是刻意的：端到端链路要在手机 shell 里、在 CI 里都能跑起来，
少一个 wheel 就少一类环境问题。解码器对最常见的「所有行 filter=0」做了
快路径（Android 截图基本都是），退化路径也保持正确。
"""

from __future__ import annotations

import struct
import zlib

_SIG = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    )


def encode_rgb(width: int, height: int, rgb: bytes) -> bytes:
    """把紧密排列的 RGB 字节编码成 PNG。"""
    if len(rgb) != width * height * 3:
        raise ValueError("rgb 长度与尺寸不符")
    out = bytearray(_SIG)
    out += _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    row = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        raw += rgb[y * row : (y + 1) * row]
    out += _chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    out += _chunk(b"IEND", b"")
    return bytes(out)


def write_png(path: str, width: int, height: int, rgb: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(encode_rgb(width, height, rgb))


def read_png(data: bytes, stride: int = 1) -> tuple[int, int, bytearray]:
    """解码 PNG，返回 (宽, 高, RGB 字节)。

    `stride` 为整数抽样步长：stride=4 表示每 4 行、每 4 列取一个像素。
    返回的宽高是抽样之后的尺寸。
    """
    if not data.startswith(_SIG):
        raise ValueError("不是 PNG")
    stride = max(1, int(stride))

    pos = 8
    idat = bytearray()
    width = height = bit_depth = color_type = None
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if bit_depth != 8:
                raise ValueError(f"只支持 8 bit，收到 {bit_depth}")
            if interlace != 0:
                raise ValueError("不支持隔行 PNG")
            if color_type not in (0, 2, 4, 6):
                raise ValueError(f"不支持颜色类型 {color_type}")
        elif tag == b"IDAT":
            idat += payload
        elif tag == b"IEND":
            break
    if width is None:
        raise ValueError("缺少 IHDR")

    raw = zlib.decompress(bytes(idat))
    bpp = _CHANNELS[color_type]
    row_len = width * bpp
    step = row_len + 1

    rows: list[bytes] = []
    # 快路径：所有 scanline 的 filter 字节都是 0，可以整块切片，避免逐字节循环。
    if set(raw[0::step]) == {0}:
        flat = b"".join(raw[i * step + 1 : (i + 1) * step] for i in range(height))
        rows = [flat[i * row_len : (i + 1) * row_len] for i in range(0, height, stride)]
    else:
        prev = bytearray(row_len)
        for y in range(height):
            ftype = raw[y * step]
            cur = bytearray(raw[y * step + 1 : (y + 1) * step])
            if ftype == 1:
                for i in range(bpp, row_len):
                    cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
            elif ftype == 2:
                for i in range(row_len):
                    cur[i] = (cur[i] + prev[i]) & 0xFF
            elif ftype == 3:
                for i in range(row_len):
                    left = cur[i - bpp] if i >= bpp else 0
                    cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
            elif ftype == 4:
                for i in range(row_len):
                    left = cur[i - bpp] if i >= bpp else 0
                    ul = prev[i - bpp] if i >= bpp else 0
                    cur[i] = (cur[i] + _paeth(left, prev[i], ul)) & 0xFF
            elif ftype != 0:
                raise ValueError(f"非法 filter 类型 {ftype}")
            if y % stride == 0:
                rows.append(bytes(cur))
            prev = cur

    # 取抽样列，并统一转成 RGB。
    xs = range(0, width, stride)
    out_w = len(xs)
    out_h = len(rows)
    dst = bytearray(out_w * out_h * 3)

    if color_type == 2:
        for y, row in enumerate(rows):
            base = y * out_w * 3
            for k, x in enumerate(xs):
                s = x * 3
                d = base + k * 3
                dst[d : d + 3] = row[s : s + 3]
    elif color_type == 6:
        for y, row in enumerate(rows):
            base = y * out_w * 3
            for k, x in enumerate(xs):
                s = x * 4
                d = base + k * 3
                dst[d : d + 3] = row[s : s + 3]
    elif color_type == 4:
        for y, row in enumerate(rows):
            base = y * out_w * 3
            for k, x in enumerate(xs):
                v = row[x * 2]
                d = base + k * 3
                dst[d] = dst[d + 1] = dst[d + 2] = v
    else:  # 灰度
        for y, row in enumerate(rows):
            base = y * out_w * 3
            for k, x in enumerate(xs):
                v = row[x]
                d = base + k * 3
                dst[d] = dst[d + 1] = dst[d + 2] = v

    return out_w, out_h, dst
