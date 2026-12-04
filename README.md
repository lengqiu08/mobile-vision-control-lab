# mobile-vision-control-lab

**一条「视觉检测 → 控制决策 → 触摸注入」的完整闭环实验台**，用 YOLO/连通域做检测，
以 shell uid 2000 的通道能力为约束，把「AI 压枪」拆成可以分别测量、分别复现的三段。

零依赖（纯标准库）即可跑通全部测试与仿真；YOLO 推理是可选加速项。

```
感知 ──→ 识别 ──→ 决策 ──→ 执行
抓屏        检测        压枪控制      触摸注入
```

> **边界先写在最前面**：本仓库只在自己控制的靶场（`lvc/range.py`、`web/range.html`）上验证链路，
> 不含任何面向联机游戏画面/进程的检测、注入或反检测逻辑，也不提供对局可用成品。
> 原因与替代方向见 [docs/scope.md](docs/scope.md)。

---

## 为什么值得看

大多数同类项目把「模型」当核心，但实测下来瓶颈根本不在这：

| 结论 | 数据 | 位置 |
|---|---|---|
| 延迟预算是 **3 个采样周期**，越过就发散 | 60fps 下 50ms → rms 1.17px；66.7ms → **137px**（不补偿才 63px） | [docs/results.md](docs/results.md) |
| 高延迟下只能拿增益换稳定，窗口很窄 | 66ms 时 kp=0.12 → 3.46px，两侧（0.2 / 0.08）都发散 | 同上 |
| 微分项随帧率放大，换采样率必须重调 | 未加低通时 120fps 退化 10 倍 | [docs/architecture.md](docs/architecture.md) §2.3 |

这三条决定了：先做快链路，再谈算法；换设备就要重新标定。

## 三段结构

| 段 | 代码 | 回答什么 | 需要设备 |
|---|---|---|---|
| **A** 通道基准 | `lvc/bench.py` `lvc/bridge.py` | 抓屏/注入的真实延迟与粒度 | 是 |
| **B** 控制算法 | `lvc/control.py` `lvc/sim.py` | 给定延迟下控制律是否稳定、残差多大 | 否 |
| **C** 闭环验证 | `lvc/loop.py` `lvc/range.py` `web/range.html` | 三段拼起来能不能命中 | 否（合成）/ 是（真机） |
| **E** 音游打歌 | `rhythm/` | 离散事件怎么对上时间轴（下落式 4K/7K） | 否（合成）/ 是（真机） |

```
lvc/
├── png.py        纯标准库 PNG 编解码（支持抽样解码，省内存）
├── range.py      合成靶场：确定性、可判定，闭环的真值来源
├── detect.py     BlobDetector（零依赖）/ YoloDetector（onnxruntime）
├── control.py    前馈 + PID + 限速待办池 + 亚像素进位；模式估计器
├── sim.py        后坐力仿真、指标、延迟/帧率/增益扫描、失稳阈值
├── loop.py       看→算→动→再看
├── bridge.py     通道抽象：synthetic / bridge(HTTP) / adb
└── bench.py      延迟基准与统计（p50 / p95，不报均值）

rhythm/           下落式音游（Malody 一类）—— 离散时序，不是 PID
├── chart.py      谱面模型与确定性生成器
├── render.py     渲染：音符下沿压线 = 该按的时刻
├── detect.py     逐 lane 切竖直亮段，输出下沿 y
├── track.py      跨帧关联 + 下落速度自动标定
├── sched.py      判定窗口与调度（lead = 实测延迟）
└── sim.py        全链路仿真：渲染→检测→跟踪→调度→判定
```

## 快速开始

```bash
git clone https://github.com/lengqiu08/mobile-vision-control-lab
cd mobile-vision-control-lab

python -m unittest discover -s tests -t .    # 30 个测试，零依赖
python scripts/run_sim.py                    # 延迟 / 帧率 / 增益 全部表格
python scripts/demo_loop.py --steps 240      # 闭环，直接出命中率
python scripts/demo_rhythm.py                # 音游：延迟 / 抖动 / 帧率 评级表
```

不用装任何东西。想要 YOLO：

```bash
pip install numpy onnxruntime
python -c "
from lvc.detect import YoloDetector
d = YoloDetector('yolov8n.onnx')
print(d.detect(rgb, w, h)[:3])
"
```

## 真机上跑

两条通道，uid 都是 `2000(shell)`，差别只在传输层：

```bash
python scripts/bench_device.py --mode probe    # 先确认通道通不通
python scripts/bench_device.py --mode bridge   # DSHA 风格本地桥，无需 adb
python scripts/bench_device.py --mode adb      # adb exec-out / input tap
```

`--mode bridge` 的坐标动作要同一帧的 `observationId` 且一次性——这逼着调用方遵守
「看一帧、动一次」，`BridgeInjector` 拿不到凭据会直接抛错，而不是退化成一个盲点击。

真机闭环：

```bash
# 1. 把 web/range.html 在手机上打开
# 2. 确认屏幕上就是它
python scripts/demo_loop.py --device bridge --steps 120
```

> 本仓库的设备侧数字目前是**待测**状态：跑测试的这台机器上屏幕读取授权是关闭的，
> 所以 [docs/results.md](docs/results.md) §6 没有任何编造的数字。开授权后一条命令即可补齐。

## 音游是另一个问题（`rhythm/`）

射击是连续跟踪，音游是离散事件——按早按晚都只有一次机会。所以那边不用 PID，用**预测**：
估出每个音符的命中时刻 `t_hit`，在 `t_hit - lead` 按下，`lead` 就是你实测的链路延迟。

| 延迟 | 做补偿 | 不补 |
|---|---|---|
| 33 ms | 100% PERFECT | 80%（全 GREAT） |
| 66 ms | 100% PERFECT | 50%（全 GOOD） |

同样 66ms，差 50 个百分点：**射击里延迟是噪声，音游里（只要稳定）延迟是可被前馈掉的常量**，
真正补不掉的是抖动（35ms 抖动 → 86.7%）。详见 [docs/rhythm.md](docs/rhythm.md)。

## 关于「压枪」本身

压枪在这套代码里就是一个跟踪控制问题：

```
输出 = 前馈(第 i 发的模式位移) + PID(检测残差)
```

- **前馈**吃已知扰动：`PatternEstimator` 从录制轨迹里按中位数估计每发位移（对漏检/误检免疫）。
- **反馈**吃未知残差：PID + 死区 + 一阶低通 + 限速待办池 + 亚像素进位。
- 限速不能用截断（会静默吃掉大位移），必须用 pending backlog——这个 bug 有回归测试锁着。

## 许可与责任

MIT。代码可用于你自己的靶场、训练器、赛事机器人、自动化测试。
把它接到联机游戏上属于使用者自己的选择，风险与后果自负；作者不为此提供支持。
