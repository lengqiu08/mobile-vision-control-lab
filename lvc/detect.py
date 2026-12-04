"""检测层。

两种实现，同一套接口：

* `BlobDetector` —— 纯标准库。对自建靶场的高饱和目标色做阈值 + 连通域，
  几十毫秒一帧，用来在没有 GPU、没有 onnxruntime 的环境里跑通整条链路，
  也是 CI 里唯一会真正执行的检测器。
* `YoloDetector` —— 需要 `numpy` + `onnxruntime` 和一个 ONNX 模型。
  负责真实场景（包括你自己录的素材）里的检测；预处理做 letterbox，
  后处理做类别阈值 + NMS，兼容 YOLOv8 风格的 `[1, 4+nc, N]` 输出。

两者都只做「出框」，不做任何跟具体游戏绑定的逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence


@dataclass
class Detection:
    x: float  # 框中心
    y: float
    w: float
    h: float
    score: float = 1.0
    cls: int = 0

    @property
    def area(self) -> float:
        return self.w * self.h

    def contains(self, px: float, py: float) -> bool:
        return abs(px - self.x) <= self.w / 2 and abs(py - self.y) <= self.h / 2


# ---------------------------------------------------------------- 工具函数


def mask_from_rgb(
    rgb: bytes | bytearray,
    width: int,
    height: int,
    predicate: Callable[[int, int, int], bool],
) -> bytearray:
    """对每个像素跑 predicate，返回 0/1 掩码。"""
    mask = bytearray(width * height)
    for i in range(width * height):
        b = i * 3
        if predicate(rgb[b], rgb[b + 1], rgb[b + 2]):
            mask[i] = 1
    return mask


def connected_components(
    mask: bytearray | bytes,
    width: int,
    height: int,
    min_area: int = 20,
    max_area: int | None = None,
) -> list[Detection]:
    """4 邻域连通域标记，返回外接框与质心（按面积降序）。"""
    seen = bytearray(width * height)
    out: list[Detection] = []
    for start in range(width * height):
        if not mask[start] or seen[start]:
            continue
        stack = [start]
        seen[start] = 1
        area = 0
        sum_x = sum_y = 0
        minx, miny, maxx, maxy = width, height, -1, -1
        while stack:
            idx = stack.pop()
            y, x = divmod(idx, width)
            area += 1
            sum_x += x
            sum_y += y
            if x < minx:
                minx = x
            if x > maxx:
                maxx = x
            if y < miny:
                miny = y
            if y > maxy:
                maxy = y
            if x > 0 and mask[idx - 1] and not seen[idx - 1]:
                seen[idx - 1] = 1
                stack.append(idx - 1)
            if x + 1 < width and mask[idx + 1] and not seen[idx + 1]:
                seen[idx + 1] = 1
                stack.append(idx + 1)
            if y > 0 and mask[idx - width] and not seen[idx - width]:
                seen[idx - width] = 1
                stack.append(idx - width)
            if y + 1 < height and mask[idx + width] and not seen[idx + width]:
                seen[idx + width] = 1
                stack.append(idx + width)
        if area < min_area or (max_area is not None and area > max_area):
            continue
        out.append(
            Detection(
                x=sum_x / area,
                y=sum_y / area,
                w=float(maxx - minx + 1),
                h=float(maxy - miny + 1),
                score=min(1.0, area / 400.0),
            )
        )
    out.sort(key=lambda d: d.area, reverse=True)
    return out


def select_target(
    dets: Sequence[Detection], cx: float, cy: float
) -> Detection | None:
    """选离准星最近的目标；同距离时优先大的。"""
    if not dets:
        return None
    return min(dets, key=lambda d: ((d.x - cx) ** 2 + (d.y - cy) ** 2, -d.area))


def nms(dets: Iterable[Detection], iou_thr: float = 0.45) -> list[Detection]:
    boxes = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for cand in boxes:
        if all(_iou(cand, k) <= iou_thr for k in kept):
            kept.append(cand)
    return kept


def _iou(a: Detection, b: Detection) -> float:
    ax1, ay1 = a.x - a.w / 2, a.y - a.h / 2
    ax2, ay2 = a.x + a.w / 2, a.y + a.h / 2
    bx1, by1 = b.x - b.w / 2, b.y - b.h / 2
    bx2, by2 = b.x + b.w / 2, b.y + b.h / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _is_range_target(r: int, g: int, b: int) -> bool:
    """自建靶场目标色：高饱和橙红（242,92,40）及其抗锯齿边缘。"""
    return r > 170 and 45 <= g <= 165 and b < 120 and r - g > 70


class BlobDetector:
    """阈値 + 连通域。接口与 YoloDetector 一致。"""

    name = "blob"

    def __init__(self, min_area: int = 40, max_area: int = 20000) -> None:
        self.min_area = min_area
        self.max_area = max_area

    def detect(self, rgb: bytes | bytearray, width: int, height: int) -> list[Detection]:
        mask = mask_from_rgb(rgb, width, height, _is_range_target)
        return connected_components(mask, width, height, self.min_area, self.max_area)


class YoloDetector:
    """ONNX Runtime 推理。构造时会立即校验依赖，缺依赖直接抛 ImportError。

    用法::

        det = YoloDetector("yolov8n.onnx", size=640, conf=0.35)
        dets = det.detect(rgb, w, h)
    """

    name = "yolo"

    def __init__(
        self,
        model_path: str,
        size: int = 640,
        conf: float = 0.35,
        iou: float = 0.45,
        providers: Sequence[str] | None = None,
    ) -> None:
        try:
            import numpy as np  # noqa: F401
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - 环境相关
            raise ImportError(
                "YoloDetector 需要 numpy 与 onnxruntime：pip install numpy onnxruntime"
            ) from exc
        self._np = np
        self.size = size
        self.conf = conf
        self.iou = iou
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(
            model_path, sess_options=opts, providers=list(providers or ["CPUExecutionProvider"])
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

    def _letterbox(self, rgb, w, h):
        np = self._np
        img = np.frombuffer(bytes(rgb), dtype=np.uint8).reshape(h, w, 3)
        r = min(self.size / w, self.size / h)
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        # 最近邻缩放，避免引入 cv2 依赖
        ys = (np.arange(nh) * (h / nh)).astype(np.int32).clip(0, h - 1)
        xs = (np.arange(nw) * (w / nw)).astype(np.int32).clip(0, w - 1)
        resized = img[ys][:, xs]
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), r, left, top

    def detect(self, rgb, width: int, height: int) -> list[Detection]:
        np = self._np
        blob, ratio, pad_x, pad_y = self._letterbox(rgb, width, height)
        pred = self.sess.run([self.output_name], {self.input_name: blob})[0]
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] < pred.shape[1]:  # [4+nc, N] -> [N, 4+nc]
            pred = pred.T
        boxes = pred[:, :4]
        scores_all = pred[:, 4:]
        cls_ids = scores_all.argmax(axis=1)
        scores = scores_all[np.arange(len(cls_ids)), cls_ids]
        keep = scores >= self.conf
        boxes, scores, cls_ids = boxes[keep], scores[keep], cls_ids[keep]
        if len(boxes) == 0:
            return []
        # xywh(中心) -> xyxy
        cx, cy, bw, bh = boxes.T
        x1 = (cx - bw / 2 - pad_x) / ratio
        y1 = (cy - bh / 2 - pad_y) / ratio
        x2 = (cx + bw / 2 - pad_x) / ratio
        y2 = (cy + bh / 2 - pad_y) / ratio
        dets = [
            Detection(
                x=float((a + c) / 2),
                y=float((b + d) / 2),
                w=float(max(0.0, c - a)),
                h=float(max(0.0, d - b)),
                score=float(s),
                cls=int(k),
            )
            for a, b, c, d, s, k in zip(x1, y1, x2, y2, scores, cls_ids)
        ]
        return nms(dets, self.iou)
