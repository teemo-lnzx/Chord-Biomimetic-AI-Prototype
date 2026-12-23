# 运行说明 / Running Guide

## 环境要求

- Python **3.10+**（本机验证：3.13），只用标准库，**无第三方依赖**。
- 界面需要 `tkinter`：Windows 官方安装包自带；Linux 可能需 `sudo apt install python3-tk`。
- 不需要联网、不需要 GPU。跑实验（无界面）时也不需要 tkinter。

## 目录结构

```
Chord-Biomimetic-AI-Prototype/
├── README.md            项目简介（中文）
├── 当前设计.txt          设计说明中文版（通俗精简）
├── DESIGN_EN.md         设计说明英文版
├── RUNNING.md           本运行说明
├── LICENSE              MIT
└── code/
    ├── run_crab.py          实时界面（中文）
    ├── run_crab_en.py       实时界面（英文）
    ├── exp_crab.py          多种子对照实验（无界面）
    ├── conv_probe.py        卷积 + 池化的小实验（无界面）
    ├── crab.py              感知 / 建帧 / 选路 / 学习 / 老师
    ├── framework.py         纯图记忆内核
    └── world.py             2D 世界
```

## 启动界面

所有命令在 `code/` 目录下执行：

```bash
cd code
python run_crab.py        # 中文界面
python run_crab_en.py     # 英文界面
```

Windows 上若 `python` 不在 PATH，可用 `py -3 run_crab.py`，或写完整路径（如 `C:\Users\<你>\Python313\python.exe run_crab.py`）。

窗口打开后自动开始跑：默认是 **训练模式**（有老师示范），可点按钮或按 `T` 切到 **自主模式**（无老师，只靠奖惩）。

### 按键与控件

| 操作 | 作用 |
|---|---|
| `空格` | 暂停 / 继续 |
| `R` | 重来（重建世界、网和螃蟹） |
| `T` | 切换 训练（demo）/ 自主 |
| `+` / `-` | 速度档位加 / 减（1× / 8× / Max 三档，默认 8×） |
| `1` `2` `3` | 直接选 1× / 8× / Max |
| 按钮 `Mode: Train (demo)` | 切换训练 / 自主 |
| 按钮 `Show experience` | 打开分层经历图窗口（节点 + 边，可滚动、缩放，点节点看说明） |
| 复选 `Short-term memory` | 开/关短期记忆清理（默认开） |

右栏显示：tick、状态、速度、模式、饱食度、钳子、夹着的东西、吃 / 进巢 / 毒计数、帧数 / 边数，
以及当前短期记忆设置与已删节点数；界面里还有 16×9 视野小图、螃蟹身上的饥饿指示圈。

### 英文界面较中文版的差别

`run_crab_en.py` 只把界面文案换成英文（窗口标题、按钮、右栏、提示气泡、分层图标题、节点说明等），
感知、网络与逻辑和 `run_crab.py` 完全一致，两者可对照运行。
少数节点标签本身（如 `气`、`触`、`变`、`动`、`钳合`、`夹物`、`饥饿`）属于数据层标识，英文界面里保留原样，以便与网里的标签一一对应。

## 跑实验（无界面）

```bash
cd code
python exp_crab.py sgp                 # 指定配置：来源组 + 短期记忆
python exp_crab.py obs3o5 sg sgp obs3o5p   # 一次跑多个配置
python conv_probe.py                   # 卷积 + 池化位置泛化小实验
```

- 每个配置跑 6 个种子（7, 11, 23, 31, 41, 43），每种子教学 24000 拍 → 自主 16000 拍，多进程并行。
- 常用配置：`obs3o5`（基线：关来源组、关短期记忆）、`sg`（只开来源组）、`obs3o5p`（只开短期记忆）、`sgp`（来源组 + 短期记忆）。
- 不传参数时默认跑 `base` 和 `chain`（见 `exp_crab.py`），完整耗时会随配置和 CPU 核数变化，通常数分钟。

## 常见问题

- **`ModuleNotFoundError: No module named 'tkinter'`**：当前 Python 没带 tkinter。改用带 tkinter 的官方 Python（Windows 安装时勾选 `tcl/tk and IDLE`）。
- **窗口一闪而过 / 立即退出**：通常是按了 Ctrl+C 或关闭窗口；重新运行即可，没有状态残留（网和世界每次重建，不落盘）。
- **实验很慢**：6 种子 × 40000 拍较吃 CPU，可一次只跑一个配置（如 `python exp_crab.py sgp`）。
