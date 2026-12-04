"""mobile-vision-control-lab：视觉闭环实验台。

三段可独立复现：
    A 通道基准  —— lvc.bench / lvc.bridge
    B 控制算法  —— lvc.control / lvc.sim
    C 闭环验证  —— lvc.loop / lvc.range

所有模块只依赖标准库；YOLO 推理是可选加速项（见 pyproject 的 [yolo]）。
"""

__version__ = "0.1.0"
__all__ = [
    "bench",
    "bridge",
    "control",
    "detect",
    "loop",
    "png",
    "range",
    "sim",
]
