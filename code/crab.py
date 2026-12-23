"""螃蟹（纯图记忆驱动 · 2D）

差异（相对磷虾）：
  - 视觉 100 像素 → 固定卷积+池化 → 位置无关 4 + 5 段方向 ×4 = 24 个先天节点
  - 触觉 3 路、嗅觉 2 路（巢味 / 毒味；食物只靠视觉）、自身状态 3 路（钳合 / 夹物 / 饥饿）→ 共 32 个先天节点
  - 动作 6 个：L / R / F / B / G（钳开↔合）/ W（等）
  - 任务（饥饿系统）：
      饥饿（satiety < HUNGER_TH）：靠近食物 → 直接吃（即时 +1，回饱食度）
      饱食（satiety >= HUNGER_TH）：食物只能夹住，夹住搬回巢穴 → 进巢放下（延迟 +1）
  - 选路：hops=6、beam=6
  - 学习：当拍 帧→动作 训练 + 整链信用分摊
"""

import math
import random

import framework
from framework import (
    Net, KIND_SMELL, KIND_MOTOR, KIND_REWARD, KIND_PAIN, KIND_SITU,
)
from conv_probe import CH as CONV_CH

ACTIONS = ("L", "R", "F", "B", "G", "W")
_OLF_N = 3
_OLF_TAGSI = "LMR"
LIGHT_TH = 0.12
NSMELL = 2
NDIR = 5

SEQ_BEAM = 6
SEQ_HOPS = 1
PRED_OUTCOME = True
TRAIN_LR = 0.25
TEACH_TRAIN = False          # 示范训练：老师示范的动作当作 +1 实际结果（密集信号），仅训练阶段
TEACH_LR = 0.05
TEACH_CONTRAST = True        # 对比式示范：老师动作 +1，其余动作 -1（同一帧上做对比）
TRAIN_OUTCOME_IN_TEACH = False  # 老师示范期间也按真实结果训练同一线
TRAIN_ONLY_OUTCOME = True    # 只在有实际结果(吃/进巢/毒)时训练线权（0 结果不冲淡已学的线权）
LOOK_TAG = False             # 中层 K1 键加上“视野主色通道”粗标签（绿/红/蓝/亮/无）
KEY_MODE = "goal"            # K1 键模式：old=旧 K1；goal=目标类别+方位档+状态（由类别能量/嗅觉方向导出）
GOAL_BINS = 5                # goal 键的目标方位档数
OLF_DIR = True               # 有方向的嗅觉（每通道左/前/右三个先天节点）
OLF_TAG = False              # K1 键加上气味通道+方向
DIR_LEVELS = 0               # 中层方向档数：0=沿用 L/M/R 三档；>0=按 5 段能量重心分 DIR_LEVELS 档
GOAL_FUZZY = False           # goal 键是否允许模糊合并（False=每个键一个专属块，纯度优先）
PREV_TAG = "side"            # K1 键追加上一拍动作："act"=6 动作全写；"side"=只写 左转/右转/其它 三态
TEACHER_OBS = True           # 老师只用螃蟹自己的感知（视觉能量重心/嗅觉方向/触觉）决策，不再用上帝视角
TEACH_DEAD = 0.26            # 可观测老师的对准死区（弧度）
TEACH_HYST = 0.45            # 可观测老师的转向滞回阈值（弧度）
TEACH_SPIN_LOCK = 90         # 可观测老师：目标不在视野时的“锁定旋转方向”最少持续拍数（防左右摇摆卡死）
OLF_BINS = 5                 # 嗅觉方向分档数：3=左/前/右；5=左后/左前/前/右前/右后（需要嗅觉方位更连续时用 5）
TRAIN_LR_ZERO = None         # 结果=0 时的训练率；None 表示沿用 TRAIN_LR
MULTI_LANE = False           # 多路交叉并行选路（LLM 多段交叉）：每路独立走、交叉处只选节点不相加
MULTI_MODE = "score"         # 多路胜负：score / confidence / isolated / subtask / subtask2 / home（后三者为子任务分路实验模式）
MULTI_SUB_HOPS = 3           # 子任务分路：每一路自己走的步数（局部小图，上下文短）
MOTION_LANE = False          # 运动状态先天节点：前后两帧卷积特征链式差分（视野是否在变）
MOTION_TH = 0.06             # 帧间相对变化率 >= 它才算“在动”
MOTION_GAIN = 4.0            # 相对变化率 → 点亮强度 的放大倍数
MOTION_HOLD = 0.6            # 运动状态的链式保持系数（上一拍的残值乘它）
MOTION_SINGLE = False        # 只给一个“动”节点（是/否在变），而不是 4 个通道各一个（少切碎帧键）
SHORT_MEM = False            # 短期记忆：定时删“很久没出现且没被训练”的老帧（实验里默认关；UI 里独立开关）
PRUNE_EVERY = 2000           # 每多少拍清一次老帧
PRUNE_STALE = 10000          # 多久（拍）没出现算老
PRUNE_MIN_FOCUS = 3          # 注意力进过少于它算冷门
SRC_GROUP_PRUNE_EVERY = 2000 # 每多少拍回收“没人共享”的来源组节点（framework.SRC_GROUP 开时）
SRC_GROUP_STALE = 20000      # 组节点多久（拍）没被挂靠且只剩 <=1 帧挂它 → 回收

CREDIT_CHAIN = False       # 整链信用分摊
CREDIT_N = 24
CREDIT_DECAY = 0.85

ADAPT_RATE = 0.03
DETAIL_MIN = 0.85
EXPLORE_P = 0.12
EXPLORE_P_ALWAYS = 0.02
SPOT_K = 6
ATTN_REL = 0.35
ATTN_SOFT_DECAY = 0.5
SWITCH_COST = 0.35
MID_FOG_N = 12

STILL_TICKS = 1000
STILL_PX = 40.0
TRAIN_MANUAL = False
AUTO_TRAIN = False
TEACHER_ON = True


def _cls_energies(segs):
    """每段的三类能量：食(绿) / 毒(红+蓝) / 巢(亮土黄)。全是视野通道的固定线性组合，不写死动作。"""
    ef, ep, en = [], [], []
    for k in range(NDIR):
        rg, gr, bm, lum = segs[k]
        f = max(0.0, gr - 1.6 * max(0.0, bm) - 0.35 * max(0.0, rg))
        p = max(0.0, rg - 0.45 * lum) + max(0.0, bm - 0.30 * max(0.0, gr))
        n = max(0.0, lum - 1.8 * (f + p) - 0.06)
        ef.append(f); ep.append(p); en.append(n)
    return ef, ep, en


def _energy_bin(es, th, nbin=5):
    """类别能量 → (方位 0..nbin-1 / None, 总强度)。"""
    tot = sum(es)
    if tot < th:
        return None, 0.0
    ctr = sum(k * e for k, e in enumerate(es)) / tot
    idx = int(round(ctr / float(NDIR - 1) * (nbin - 1)))
    return min(nbin - 1, max(0, idx)), tot


def conv_features_nd(grid, ndir=NDIR):
    """固定卷积+池化（25 列 × 4 行 RGB 三维视野，不学习）：
    1) 2D 3x3 窗口 max 卷积 → 4 通道（R−G, G−R, B−mean, 亮度）
    2) 位置无关池化：全局 max ×4（视野里有没有这种特征）
    3) 水平方向池化：25 列分 5 段，段内对列求和 ×4 → 20 个方向节点
    4) 垂直方向池化：4 行分 2 带（上/下），带内求和 ×4 → 8 个高低节点
    返回 (pooled[4], hsegs[ndir][4], vsegs[2][4])。"""
    rows, cols = len(grid), len(grid[0])
    chs = [[[0.0] * cols for _ in range(rows)] for _ in range(4)]
    for j in range(rows):
        for i in range(cols):
            r, g, b = grid[j][i]
            chs[0][j][i] = r - g if r > g else 0.0
            chs[1][j][i] = g - r if g > r else 0.0
            m = (r + g) * 0.5
            chs[2][j][i] = b - m if b > m else 0.0
            chs[3][j][i] = 0.299 * r + 0.587 * g + 0.114 * b
    conv = [[[0.0] * cols for _ in range(rows)] for _ in range(4)]
    for c in range(4):
        src = chs[c]
        dst = conv[c]
        for j in range(rows):
            j0 = max(0, j - 1); j1 = min(rows - 1, j + 1)
            for i in range(cols):
                i0 = max(0, i - 1); i1 = min(cols - 1, i + 1)
                best = 0.0
                for jj in range(j0, j1 + 1):
                    row = src[jj]
                    for ii in range(i0, i1 + 1):
                        if row[ii] > best:
                            best = row[ii]
                dst[j][i] = best
    pooled = [max(max(conv[c][j]) for j in range(rows)) for c in range(4)]
    hsegs = []
    step = cols / float(ndir)
    for k in range(ndir):
        lo = int(round(k * step)); hi = int(round((k + 1) * step))
        acc = [0.0, 0.0, 0.0, 0.0]
        for c in range(4):
            cv_ = conv[c]
            for j in range(rows):
                row = cv_[j]
                for i in range(lo, hi):
                    acc[c] += row[i]
        hsegs.append(acc)
    vsegs = []
    half = rows // 2
    for band in (range(0, half), range(half, rows)):
        acc = [0.0, 0.0, 0.0, 0.0]
        for c in range(4):
            cv_ = conv[c]
            for j in band:
                acc[c] += sum(cv_[j])
        vsegs.append(acc)
    return pooled, hsegs, vsegs


class Crab:
    def __init__(self, net: Net, rng=None):
        global _OLF_N, _OLF_TAGSI
        _OLF_N = 5 if int(OLF_BINS) >= 5 else 3
        _OLF_TAGSI = "01234" if _OLF_N == 5 else "LMR"
        self.net = net
        self.rng = rng or random.Random(11)

        def NN(kind, label):
            got = net.signal_nodes.get((kind, label))
            if got is not None:
                return got
            return net.new_node(kind, label)

        self.conv_pool = [NN(KIND_SMELL, "cv%d" % c) for c in range(CONV_CH)]
        self.conv_dir = {(d, c): NN(KIND_SMELL, "cv%s%d" % (d, c))
                         for d in range(NDIR) for c in range(CONV_CH)}
        self.conv_v = {(band, c): NN(KIND_SMELL, "cvV%s%d" % (band, c))
                       for band in range(2) for c in range(CONV_CH)}
        self.touch = [NN(KIND_SMELL, "触%d" % k) for k in range(3)]
        self.olf = [NN(KIND_SMELL, "气%d" % k) for k in range(NSMELL)]
        self.olf_dir = {(ch, si): NN(KIND_SMELL, "气%s%s" % (ch, _OLF_TAGSI[si]))
                        for ch in range(NSMELL) for si in range(_OLF_N)}
        self.motion = [NN(KIND_SMELL, "变%d" % c) for c in range(CONV_CH)]
        self.motion_single = NN(KIND_SMELL, "动")
        self.n_clamp = NN(KIND_SMELL, "钳合")
        self.n_carry = NN(KIND_SMELL, "夹物")
        self.n_hungry = NN(KIND_SMELL, "饥饿")
        self.reward_node = NN(KIND_REWARD, "奖")
        self.pain_node = NN(KIND_PAIN, "痛")
        self.motor = {d: NN(KIND_MOTOR, "动" + d) for d in ACTIONS}

        self.last_seeds = {}
        self.last_act = "F"
        self._pending_reward = False
        self._pending_pain = False
        self._pos_ring = []
        self._prev_situ = None
        self._adapt = {}
        self._focus_prev = ()
        self._fog_smell = []
        self._conv_hist = {}
        self._recent = []
        self._sens_nodes = (list(self.conv_pool) + list(self.conv_dir.values())
                            + list(self.conv_v.values()) + list(self.motion)
                            + [self.motion_single]
                            + list(self.touch) + list(self.olf)
                            + list(self.olf_dir.values())
                            + [self.n_clamp, self.n_carry, self.n_hungry])
        self._segs_now = None
        self._spin_dir = "R"
        self._spin_lock_left = 0
        self._sd_now = None
        self._motion_prev = None
        self._motion_val = [0.0] * CONV_CH
        self.last_prune_n = 0
        self.prune_total = 0

    # ---------- 感知 ----------
    def sense(self, world, me, tick):
        seeds = {}
        parts = []
        grid, _op = world.raster(me.heading)
        rel_floor = 0.008
        CONV_REL = 0.015
        pooled, segs, vsegs = conv_features_nd(grid)
        self._segs_now = segs
        self._pooled_now = pooled
        for c, v in enumerate(pooled):
            node = self.conv_pool[c]
            h0 = max(self._conv_hist.get(node, 0.0), v)
            self._conv_hist[node] = h0
            on = v >= LIGHT_TH or (h0 > 0 and v >= CONV_REL * h0 and v >= rel_floor)
            if on:
                seeds[node] = min(1.0, round(v, 3))
                parts.append("cv%d" % c)
        for di in range(NDIR):
            for c, v in enumerate(segs[di]):
                node = self.conv_dir[(di, c)]
                h0 = max(self._conv_hist.get(node, 0.0), v)
                self._conv_hist[node] = h0
                on = v >= LIGHT_TH or (h0 > 0 and v >= CONV_REL * h0 and v >= rel_floor)
                if on:
                    seeds[node] = min(1.0, round(v, 3))
                    parts.append("cv%d_%d" % (di, c))
        for band in range(2):
            for c, v in enumerate(vsegs[band]):
                node = self.conv_v[(band, c)]
                h0 = max(self._conv_hist.get(node, 0.0), v)
                self._conv_hist[node] = h0
                on = v >= LIGHT_TH or (h0 > 0 and v >= CONV_REL * h0 and v >= rel_floor)
                if on:
                    seeds[node] = min(1.0, round(v, 3))
                    parts.append("cvV%d_%d" % (band, c))
        for k, v in enumerate(world.smell()):
            if v >= LIGHT_TH:
                seeds[self.olf[k]] = round(min(1.0, v), 3)
                parts.append("气%d" % k)
        _sd = world.smell_dirs(_OLF_N)
        self._sd_now = _sd                     # 原始嗅觉方向（未经过注意力裁剪），供可观测老师读
        if OLF_DIR:
            for ch in range(NSMELL):
                for si in range(_OLF_N):
                    v = _sd[ch][si]
                    if v >= LIGHT_TH:
                        seeds[self.olf_dir[(ch, si)]] = min(1.0, round(v, 3))
                        parts.append("气%s%s" % (ch, _OLF_TAGSI[si]))
        for k, v in enumerate(world.touches()):
            if v:
                seeds[self.touch[k]] = 0.8
                parts.append("触%d" % k)
        if me.clamp:
            seeds[self.n_clamp] = 0.8
            parts.append("钳合")
        if me.carrying is not None:
            seeds[self.n_carry] = 0.9
            parts.append("夹物")
        if me.hungry():
            seeds[self.n_hungry] = 0.8
            parts.append("饥饿")
        for n in self._sens_nodes:
            on = 1.0 if n in seeds else 0.0
            base = self._adapt.get(n, 0.0)
            base = base + (on - base) * ADAPT_RATE
            self._adapt[n] = base
            if on:
                v0 = seeds[n]
                gain = 0.35 + 1.5 * max(0.0, 1.0 - base)
                seeds[n] = min(1.6, max(0.02, v0) * gain)
        if MOTION_LANE:
            # 链式差分：把上一拍与本拍的卷积特征串起来比，得到“这一路特征是否在变”；
            # 再用前一拍的值做短暂保持（链式记忆），避免跨段边界造成的闪烁。
            _cur = [sum(segs[k][ch] for k in range(NDIR)) for ch in range(CONV_CH)]
            _prv = self._motion_prev
            _mv = [0.0] * CONV_CH
            if _prv is not None:
                for ch in range(CONV_CH):
                    a_, b_ = _cur[ch], _prv[ch]
                    rel = abs(a_ - b_) / (a_ + b_ + 1e-9)
                    _mv[ch] = max(rel, self._motion_val[ch] * MOTION_HOLD)
            self._motion_prev = _cur
            self._motion_val = _mv
            if MOTION_SINGLE:
                _hit = [ch for ch in range(CONV_CH) if _mv[ch] >= MOTION_TH]
                if _hit:
                    seeds[self.motion_single] = min(1.0, round(max(_mv[ch] for ch in _hit) * MOTION_GAIN, 3))
                    parts.append("动")
            else:
                for ch in range(CONV_CH):
                    if _mv[ch] >= MOTION_TH:
                        seeds[self.motion[ch]] = min(1.0, round(_mv[ch] * MOTION_GAIN, 3))
                        parts.append("变%d" % ch)
        world._last_px = grid
        return seeds, "|".join(parts) or "-"

    # ---------- 选路 + 学习 ----------
    def tick(self, world, me, tick, dt, manual_act=None):
        net = self.net
        seeds, key = self.sense(world, me, tick)
        _res_ate = self._pending_reward
        _res_hit = self._pending_pain
        if self._pending_reward:
            seeds[self.reward_node] = 1.6
        if self._pending_pain:
            seeds[self.pain_node] = 1.6
        self._pending_reward = False
        self._pending_pain = False

        signals = (list(self.olf) + list(self.touch) + list(self.conv_pool)
                   + list(self.conv_dir.values()) + list(self.conv_v.values())
                   + list(self.olf_dir.values()) + list(self.motion)
                   + [self.motion_single]
                   + [self.n_clamp, self.n_carry, self.n_hungry])
        members = [n for n in seeds if n in signals]
        if not members:
            seeds[self.motor["F"]] = 0.6

        sal = max((seeds[n] for n in members), default=0.0)
        salient = sal >= DETAIL_MIN

        _prev = set(self._focus_prev)

        def _eff(n):
            return seeds.get(n, 0.0) + (SWITCH_COST if n in _prev else 0.0)

        def _rank(n):
            return (_eff(n), net.focus.get(n, 0), -n)

        ranked = sorted(members, key=_rank, reverse=True)
        if ATTN_REL > 0 and ranked:
            top_s = max(_eff(n) for n in ranked)
            cand = [n for n in ranked if _eff(n) >= ATTN_REL * top_s]
            kept = (cand or ranked)[:SPOT_K]
        else:
            kept = ranked[:SPOT_K]
        _ks = set(kept)
        weak = [n for n in ranked if n not in _ks]
        for j, sn in enumerate(weak):
            if sn in seeds:
                seeds[sn] = round(seeds[sn] * (ATTN_SOFT_DECAY ** (j + 1)), 3)
                if seeds[sn] <= 0.0:
                    del seeds[sn]
        members = kept
        self._focus_prev = tuple(net.label[n] for n in kept)
        for n in kept:
            net.focus[n] = net.focus.get(n, 0) + 1

        segs = self._segs_now or [[0.0] * CONV_CH] * NDIR
        ens = [max(s) for s in segs]
        tot = sum(ens)
        if tot <= 1e-9:
            dir_tag = "无光"
        else:
            ctr = sum(i * e for i, e in enumerate(ens)) / tot
            if ctr < (NDIR - 1) / 2.0 - 0.35:
                dir_tag = "L"
            elif ctr > (NDIR - 1) / 2.0 + 0.35:
                dir_tag = "R"
            else:
                dir_tag = "M"
        if DIR_LEVELS > 0 and tot > 1e-9:
            _lv = max(3, int(DIR_LEVELS))
            _idx = int(round(ctr / float(NDIR - 1) * (_lv - 1)))
            _idx = min(_lv - 1, max(0, _idx))
            dir_tag = "D%d" % _idx
        look_tag = ""
        if LOOK_TAG:
            _pl = self._pooled_now or (0.0, 0.0, 0.0, 0.0)
            _cr, _cg, _cb, _lum = _pl
            _mx = max(_cr, _cg, _cb)
            if _mx < 0.06:
                look_tag = "亮" if _lum >= 0.06 else "无"
            elif _cb > 0.25 * (_cr + _cg) + 0.03:
                look_tag = "蓝"
            elif _cg >= _cr:
                look_tag = "绿"
            else:
                look_tag = "红"
        labs = sorted(net.label[n] for n in kept)
        spot_key = "D%s|%s" % (dir_tag, "|".join(labs))
        situ = None
        if salient:
            situ, _ = net.situ_node(spot_key, "情" + spot_key[:48], members=members, level=0, tick=tick)
            seeds[situ] = 1.0

        sm = sum(1 for x in self.olf[:2] if x in seeds)
        smd = [ch for ch in range(NSMELL)
               if any(self.olf_dir[(ch, si)] in seeds for si in range(3))]
        self._fog_smell.append(1 if sm > 0 else 0)
        if len(self._fog_smell) > MID_FOG_N:
            del self._fog_smell[:-MID_FOG_N]
        has_smell = any(self._fog_smell)
        clamp_tag = "钳合" if me.clamp else "钳开"
        carry_tag = "夹物" if me.carrying is not None else "空"
        hung_tag = "饿" if me.hungry() else "饱"
        # 嗅觉方向大意：哪种气味在左/前/右
        def _sm_tag(ch):
            if ch not in smd:
                return "-"
            dd = [seeds.get(self.olf_dir[(ch, si)], 0.0) for si in range(_OLF_N)]
            if max(dd) <= 0.0:
                return "-"
            if _OLF_N == 5:
                ctr = sum(i * v for i, v in enumerate(dd)) / max(1e-9, sum(dd)) - 2.0
                if ctr > 0.3:
                    return "R"
                if ctr < -0.3:
                    return "L"
                return "M"
            if dd[2] > dd[0] * 1.5 + 1e-6:
                return "R"
            if dd[0] > dd[2] * 1.5 + 1e-6:
                return "L"
            return "M"
        _smt = "巢%s毒%s" % (_sm_tag(0), _sm_tag(1))
        if KEY_MODE == "goal":
            _ef, _ep, _en = _cls_energies(segs)
            _ds = [[] for _ in range(2)]
            for ch in range(2):
                for si in range(_OLF_N):
                    _ds[ch].append(seeds.get(self.olf_dir[(ch, si)], 0.0))
            def _olf_bin(ch):
                dd = _ds[ch]
                if max(dd) < 0.12:
                    return None
                ssum = max(1e-9, sum(dd))
                if _OLF_N == 5:
                    ctr_ = sum(i * v for i, v in enumerate(dd)) / ssum  # 0..4
                    return int(round(ctr_))
                ctr_ = (dd[2] - dd[0]) / ssum
                return 0 if ctr_ < -0.2 else (4 if ctr_ > 0.2 else 2)
            if me.carrying is not None:
                b_, t_ = _energy_bin(_en, 0.6, GOAL_BINS)
                src = "v" if b_ is not None else ("o" if _olf_bin(0) is not None else "-")
                b_ = b_ if b_ is not None else _olf_bin(0)
                k1 = "K1|C|%s|%s|%s|%s" % (clamp_tag, ("%s%d" % (src, b_)) if b_ is not None else "--",
                                           "强" if t_ >= 5 else "弱", hung_tag)
            else:
                # 空手找食：食物只靠视觉（食味通道已删），没有嗅觉兜底
                b_, t_ = _energy_bin(_ef, 0.2, GOAL_BINS)
                src = "v" if b_ is not None else "-"
                k1 = "K1|%s|%s|%s|%s|%s|%s" % ("H" if me.hungry() else "S", clamp_tag,
                                               ("%s%d" % (src, b_)) if b_ is not None else "--",
                                               "强" if t_ >= 1.2 else ("弱" if t_ > 0 else "-"),
                                               hung_tag, "p" if _energy_bin(_ep, 0.5, 2)[0] is not None else "-")
        elif LOOK_TAG:
            k1 = "K1|%s|%s|%s|%s|%s|%s|%s" % (dir_tag, look_tag, "味" if has_smell else "无味", _smt,
                                              clamp_tag, carry_tag, hung_tag)
        elif OLF_TAG:
            k1 = "K1|%s|%s|%s|%s|%s|%s" % (dir_tag, "味" if has_smell else "无味", _smt,
                                           clamp_tag, carry_tag, hung_tag)
        else:
            k1 = "K1|%s|%s|%s|%s|%s" % (dir_tag, "味" if has_smell else "无味",
                                        clamp_tag, carry_tag, hung_tag)
        if PREV_TAG == "side":
            k1 = k1 + "|" + ("L" if self.last_act == "L" else ("R" if self.last_act == "R" else "O"))
        elif PREV_TAG:
            k1 = k1 + "|" + self.last_act
        situ1, _ = net.situ_node(k1, "中" + k1[:26],
                                 members=([situ] if situ is not None else []) + members, level=1,
                                 fuzzy=(GOAL_FUZZY if KEY_MODE == "goal" else True), tick=tick)
        seeds[situ1] = 1.0 if situ is None else 0.9
        k2 = "K2|%s" % ("有光" if tot > 1e-9 else "无光")
        situ2, _ = net.situ_node(k2, "高" + k2[:18], members=[situ1], level=2, tick=tick)
        seeds[situ2] = 0.8
        if framework.SRC_GROUP and tick % max(1, int(SRC_GROUP_PRUNE_EVERY)) == 0:
            net.prune_groups(tick, stale=SRC_GROUP_STALE)
        main_situ = situ if situ is not None else situ1
        if self._prev_situ is not None and self._prev_situ != main_situ:
            seeds[self._prev_situ] = 0.42
        self._prev_situ = main_situ
        learn = situ1 if situ1 is not None else situ
        if learn is not None:
            if _res_ate:
                net.add_edge(self.reward_node, learn)
            if _res_hit:
                net.add_edge(self.pain_node, learn)

        done = {}
        for x in net.adj.get(learn, ()):
            if net.kind.get(x) == KIND_MOTOR:
                done[x] = True
        fresh = [self.motor[a] for a in ACTIONS if self.motor[a] not in done]

        _manual = bool(TRAIN_MANUAL and manual_act in ACTIONS)
        _teach = bool(AUTO_TRAIN and TEACHER_ON)
        if (not _manual) and (not _teach) and fresh and (not done) and self.rng.random() < EXPLORE_P:
            seeds[self.rng.choice(fresh)] = 0.95
        explore_pick = None
        if (not _manual) and (not _teach) and self.rng.random() < EXPLORE_P_ALWAYS:
            explore_pick = self.rng.choice([self.motor[a] for a in ACTIONS])
            seeds[explore_pick] = 0.95

        self.last_seeds = dict(seeds)
        avoid = set()
        manual_pick = manual_act if _manual else None
        teacher_pick = None
        if AUTO_TRAIN and TEACHER_ON and manual_pick is None:
            teacher_pick = self._teacher_action(world, me)
        if manual_pick is not None:
            winner = self.motor[manual_pick]
            work = []
        elif teacher_pick is not None:
            winner = self.motor[teacher_pick]
            work = []
        else:
            _boost, _suppress = net.valence_field(seeds, hops=1)
            if MULTI_LANE:
                _chain, winner, work, _info = self._multi_pick(net, seeds, tick, _boost, _suppress)
            else:
                _chain, winner, work = net.seq_walk(seeds, tick, avoid=avoid,
                                                    hops=SEQ_HOPS, beam=SEQ_BEAM,
                                                    rng=self.rng, layer="step",
                                                    suppress=_suppress, boost=_boost,
                                                    allow_outcome=PRED_OUTCOME)
        if explore_pick is not None:
            winner = explore_pick
        if winner is None:
            winner = self.rng.choice([self.motor[a] for a in ACTIONS])
        act = net.label[winner][1:]

        if SHORT_MEM and tick and tick % max(1, int(PRUNE_EVERY)) == 0:
            self.last_prune_n = net.prune_old(tick, stale=PRUNE_STALE, min_focus=PRUNE_MIN_FOCUS)
            self.prune_total = getattr(self, "prune_total", 0) + self.last_prune_n

        if learn is not None and winner is not None:
            net.add_edge(learn, winner)
            self._recent.append((tick, learn, winner))
            if len(self._recent) > CREDIT_N * 2:
                del self._recent[:-CREDIT_N * 2]
        if (TEACH_TRAIN or TEACH_CONTRAST) and teacher_pick is not None and learn is not None:
            if TEACH_CONTRAST:
                for _a in ACTIONS:
                    _m = self.motor[_a]
                    if _m not in net.adj.get(learn, ()):
                        net.add_edge(learn, _m)
                    net.train_edge(learn, _m, 1.0 if _m == winner else -1.0, TEACH_LR)
            elif TEACH_TRAIN:
                net.train_edge(learn, winner, 1.0, TEACH_LR)
        world.move(act, dt)
        ate, hit, placed = world.outcome(act)
        if learn is not None and winner is not None and (TRAIN_OUTCOME_IN_TEACH or teacher_pick is None):
            _actual = 1.0 if (ate or placed) else (-1.0 if hit else 0.0)
            _lr = TRAIN_LR
            if _actual == 0.0:
                if TRAIN_ONLY_OUTCOME:
                    _lr = 0.0
                elif TRAIN_LR_ZERO is not None:
                    _lr = TRAIN_LR_ZERO
            if _lr:
                net.train_edge(learn, winner, _actual, _lr)
                if CREDIT_CHAIN and _actual != 0.0:
                    for (tk, fr, ac) in self._recent:
                        age = tick - tk
                        if age <= 0 or age > CREDIT_N:
                            continue
                        if fr == learn and ac == winner:
                            continue
                        wgt = _actual * (CREDIT_DECAY ** age)
                        if abs(wgt) >= 0.02:
                            net.train_edge(fr, ac, wgt, TRAIN_LR)
        self._pending_reward = bool(ate or placed)
        self._pending_pain = bool(hit)
        self.last_act = act
        net.recency[winner] = tick
        net.record(tick, main_situ, act)

        self._pos_ring.append((me.x, me.y))
        if len(self._pos_ring) > STILL_TICKS:
            ox, oy = self._pos_ring.pop(0)
            if math.hypot(me.x - ox, me.y - oy) < STILL_PX:
                me.x = self.rng.uniform(30.0, world.w - 30.0)
                me.y = self.rng.uniform(30.0, world.h - 30.0)
                self._pos_ring.clear()
        return act, ate, hit, placed

    # ---------- 多路交叉并行选路（LLM 多段交叉，按可独立子任务分路）----------
    def _sub_lane_of(self, act, net):
        """这个动作归哪一路（按“子任务是否独立”分，不是按输入模态分）：
          clamp 钳子路：只有 G（开合钳）—— 只看近身触觉 + 自身状态（钳合/夹物/饥饿）+ 巢味，
                        不需要远距离视觉方向，几乎独立于“往哪走”。
          move  方向路：L/R/F/B —— 看远距离视觉、嗅觉方向、现有帧记忆（先吃还是带回巢）。
          idle  停等  ：W。
        返回 'clamp' / 'move' / None（W 不作为候选，除非其它路都没有）。"""
        if act == "G":
            return "clamp"
        if act in ("L", "R", "F", "B"):
            return "move"
        return None

    def _multi_pick(self, net, seeds, tick, boost, suppress):
        """多路交叉并行选路（LLM 多段交叉，按子任务分路）：
        搬运任务里有两件几乎独立的事 → 拆成两路、各自用一小块局部子图走自己的链：
          clamp 钳子路：近身触觉/自身状态/巢味 → 帧 → G（只看局部，上下文短）
          move  方向路：视觉/嗅觉方向/记忆帧 → 帧 → L/R/F/B（看路）
        交叉处：两路相交只发生在“路口帧节点” ↔ 动作 这一段——
          每一路只在自己的子任务上取分数，**交叉处只选节点、不相加**：
          两路各给出 (路口帧, 动作, 该路自己的把握/得分)，只挑一路当拍胜出，
          而不是把两路得分相加合成一个动作。
        两路各自并行（彼此不读对方的中间节点），路内向量化/逐步走小 hop。
        """
        K = net.kind
        _olf = set(self.olf) | set(self.olf_dir.values())
        _body = set(self.touch) | {self.n_clamp, self.n_carry, self.n_hungry}
        _vis = set(self._vis_nodes())
        clamp_m, move_m = set(), set()
        for a in ACTIONS:
            ln = self._sub_lane_of(a, net)
            if ln == "clamp":
                clamp_m.add(self.motor[a])
            elif ln == "move":
                move_m.add(self.motor[a])

        # 两路各自的“局部大小”：钳子路种子小（近身+状态），方向路种子大（视觉+嗅觉+帧记忆）
        clamp0 = {n: v for n, v in seeds.items() if v > 0 and (n in _body or n in _olf)}
        move0 = {n: v for n, v in seeds.items()
                 if v > 0 and (n in _vis or n in _olf or n in _body
                               or K.get(n) == KIND_SITU or K.get(n) in ("reward", "pain"))}
        # 钳子路只允许走到 G：把方向动作从这一路屏蔽掉（它不参与、也不相加）
        sup_clamp = set(suppress or ()) | move_m
        # 方向路只允许走到方向动作：钳子归钳子路
        sup_move = set(suppress or ()) | clamp_m

        lanes = []
        if clamp0:
            lanes.append(("clamp", clamp0, lambda u, v, _m=move_m: v not in _m))
        if move0:
            lanes.append(("move", move0, lambda u, v, _m=clamp_m: v not in _m))
        if MULTI_MODE == "home":
            # 按“互斥的完整子任务”拆两路（找食 / 回巢）：
            #   hunt 找食路：空手时的帧（K1|H/S…）+ 视觉/嗅觉/状态 → L/R/F/B/G（含夹住）
            #   home 回巢路：夹物时的帧（K1|C…）  + 视觉/嗅觉/状态 → L/R/F/B（回巢子任务不含 G）
            # 两路各自走自己的那一半子图（上下文只有一半），并行算；入口由自身状态（夹没夹物）选路——
            # 这是互斥的完整子任务，不需要比较两路得分、也不相加。
            _carrying = seeds.get(self.n_carry, 0.0) > 0.0
            _hunt_m = set(m for a, m in self.motor.items() if a != "W")
            _home_m = set(m for a, m in self.motor.items() if a in ("L", "R", "F", "B"))

            def _state_of(u):
                lab = net.label.get(u, "")
                if not lab.startswith("中K1|"):
                    return None            # 情节点 / 其它帧：两路都可用
                if lab.startswith("中K1|C|"):
                    return "home"
                if lab.startswith(("中K1|H|", "中K1|S|")):
                    return "hunt"
                return None

            lanes = []
            for nm, allow_act in (("hunt", _hunt_m), ("home", _home_m)):
                def eok(u, v, _nm=nm, _aa=allow_act):
                    if v in self.motor.values() and v not in _aa:
                        return False       # 本路动作范围之外的动作不走
                    st = _state_of(v)
                    return st is None or st == _nm
                lanes.append((nm, seeds, eok))
            # 两路并行各走一条链（互斥子任务，路内小图）
            picks = {}
            for nm, ls, eok in lanes:
                net.seq_walk(dict(ls), tick, hops=SEQ_HOPS, beam=SEQ_BEAM, rng=self.rng,
                             suppress=suppress,
                             boost=boost, allow_outcome=PRED_OUTCOME, edge_ok=eok)
                terms = list(getattr(net, "_last_terms", ()) or ())
                if terms:
                    terms.sort(key=lambda t: (t[0], net.recency.get(t[2], -1)), reverse=True)
                    picks[nm] = (terms[0][0], terms[0][2])
            info = {k: {"motor": v[1], "score": round(v[0], 3), "conf": 0.0,
                        "frame": None, "label": net.label[v[1]]} for k, v in picks.items()}
            if not picks:
                return [], None, [], info
            use = "home" if _carrying else "hunt"
            if use not in picks:
                use = max(picks, key=lambda k: picks[k][0])
            sc, win_m = picks[use]
            chain = [(win_m, sc)]
            net.focus[win_m] = net.focus.get(win_m, 0) + 1
            return chain, win_m, chain, info
        if MULTI_MODE == "subtask2":
            # 两路各自用“本路内部基线”比：钳子路比 G 与 W(不动)，方向路比最强与次强；
            # 交差点只选一路胜出（不相加）：比两路各自的相对优势（同尺度），拿优势大的那路。
            W = self.motor["W"]
            res = {}
            for nm, lseeds, bad in (("clamp", clamp0, move_m), ("move", move0, clamp_m)):
                if not lseeds:
                    continue
                _allow = (clamp_m | {W}) if nm == "clamp" else (move_m | {W})
                _ch, _m, _w = net.seq_walk(
                    {k: v for k, v in lseeds.items()},
                    tick, hops=MULTI_SUB_HOPS, beam=SEQ_BEAM, rng=self.rng,
                    suppress=set(suppress or ()) | bad, boost=boost,
                    allow_outcome=PRED_OUTCOME,
                    edge_ok=lambda u, v, _a=_allow: v not in (self.motor[a] for a in ACTIONS if self.motor[a] not in _a))
                terms = list(getattr(net, "_last_terms", ()) or ())
                if not terms:
                    continue
                bym = {}
                for sc, _c, m in terms:
                    if sc > bym.get(m, -1.0):
                        bym[m] = sc
                if nm == "clamp":
                    sg = bym.get(self.motor["G"], 0.0)
                    sw = bym.get(W, 0.0)
                    adv = (sg - sw) / (sg + sw + 1e-9)
                    pick = self.motor["G"] if sg >= sw else W
                    base = max(sg, sw)
                else:
                    items = sorted(bym.items(), key=lambda kv: -kv[1])
                    top_m, top_s = items[0]
                    sec_s = items[1][1] if len(items) > 1 else 0.0
                    adv = (top_s - sec_s) / (top_s + sec_s + 1e-9)
                    pick, base = top_m, top_s
                res[nm] = {"pick": pick, "adv": adv, "score": base}
            info = {k: {"motor": r["pick"], "score": round(r["score"], 3),
                        "conf": round(r["adv"], 3), "frame": None, "label": net.label[r["pick"]]}
                    for k, r in res.items()}
            if not res:
                return [], None, [], info
            win_nm = max(res, key=lambda k: (res[k]["adv"], res[k]["score"]))
            win_m = res[win_nm]["pick"]
            chain = [(win_m, res[win_nm]["score"])]
            net.focus[win_m] = net.focus.get(win_m, 0) + 1
            return chain, win_m, chain, info
        out, motor, info = net.multi_walk(
            lanes, tick, rng=self.rng, hops=MULTI_SUB_HOPS, beam=SEQ_BEAM,
            suppress=suppress, boost=boost, allow_outcome=PRED_OUTCOME, mode="isolated")
        if out is None or motor is None:
            return [], None, [], info
        chain = list(out)
        for n, _s in chain:
            if net.kind.get(n) != KIND_MOTOR:
                net.focus[n] = net.focus.get(n, 0) + 1
        return chain, motor, chain, info

    def _vis_nodes(self):
        """全部视觉特征节点（池化/方向/垂直带）。"""
        if getattr(self, "_vis_cache_net", None) is not self.net:
            vs = list(self.conv_pool) + list(self.conv_dir.values()) + list(self.conv_v.values())
            self._vis_nodes_cache = vs
            self._vis_cache_net = self.net
        return self._vis_nodes_cache

    # ---------- 可观测老师（只用螃蟹自己的感知决策；示范用）----------
    def _teacher_obs_ang(self, es, th):
        tot = sum(es)
        if tot < th:
            return None, 0.0
        ctr = sum(k * e for k, e in enumerate(es)) / tot
        return -1.05 + ctr / float(NDIR - 1) * 2.10, tot

    def _teacher_obs_smell(self, ch):
        """嗅觉方位：读原始嗅觉方向（self._sd_now，未经注意力裁剪，鼻子本来就闻得到）。
        3 档：左/前/右，正前（±0.6）返回 0 → 直走；5 档：用带符号重心。"""
        sd = getattr(self, "_sd_now", None)
        dd = list(sd[ch]) if sd is not None else [0.0] * _OLF_N
        ssum = sum(dd)
        if ssum < 0.12:
            return None
        if _OLF_N == 5:
            w = (-1.6, -0.8, 0.0, 0.8, 1.6)
            v = sum(dd[i] * w[i] for i in range(5)) / ssum
            if abs(v) < 0.22:
                # 正前 或 正后 对称抵消：用“前/后”权重区分
                front = dd[2] + 0.35 * (dd[1] + dd[3])
                rear = dd[0] + dd[4]
                if rear > front:
                    return None          # 正后方：方向不明，交给旋转搜索
                return 0.0
            return 0.6 * v
        # 3 档：左/前/右。只有“前”档占主导才算正前；左右对称（目标在正后方）→
        # 方向不明返回 None（交给旋转搜索，免得把正后当成正前直走）
        front = dd[1]
        if front >= 0.40 * ssum:
            # 正前味占主导，但仍要看左右是否“偏向一边”（斜目标）：左右差够大就偏转
            side = (dd[2] - dd[0]) / ssum
            if abs(side) < 0.18:
                return 0.0
            return 0.9 * side
        side = (dd[2] - dd[0]) / ssum
        if abs(side) < 0.18:
            return None
        return 0.9 * side

    def _teacher_action_obs(self, world, me):
        segs = self._segs_now or [[0.0] * CONV_CH] * NDIR
        ef, ep, en = _cls_energies(segs)

        # 转向统一用一个“方向锁”：任何一次转向决策都锁住方向 MIN_TURN/SPIN_LOCK 拍，
        # 期间除非目标进入死区（→F 解锁），否则不因左右符号翻边而逐拍反向
        #（视觉阈值边缘抖动、目标在正后方时 ang 符号逐拍翻转、多目标重心翻边都靠它稳）
        MIN_TURN = max(6, int(TEACH_HYST * 40))
        SPIN_LOCK = max(20, int(TEACH_SPIN_LOCK))

        def _steer(ang, dead):
            if ang is not None and abs(ang) < dead:
                self._spin_lock_left = 0
                return "F"
            if getattr(self, "_spin_lock_left", 0) > 0:
                self._spin_lock_left -= 1
                return self._spin_dir
            if ang is None:
                self._spin_dir = "R"
                self._spin_lock_left = SPIN_LOCK
            else:
                self._spin_dir = "R" if ang > 0 else "L"
                self._spin_lock_left = MIN_TURN
            return self._spin_dir

        touch0 = self.last_seeds.get(self.touch[0], 0.0) > 0.0
        if me.carrying is not None:
            ang, tot = self._teacher_obs_ang(en, 1.0)
            _sm0 = ang is None
            if _sm0:
                ang = self._teacher_obs_smell(0)
            return _steer(ang, 0.30 if _sm0 else TEACH_DEAD * 0.9)
        ang, tot = self._teacher_obs_ang(ef, 0.6)   # 低于它是边缘噪声，不算看见目标
        if (not me.hungry()) and (not me.clamp):
            if touch0 or (ang is not None and abs(ang) < 0.40 and tot >= 1.0):
                return "G"
        # 空手：食物只靠视觉；闻不到食物方向（食味已删），看不见就旋转搜索
        return _steer(ang, TEACH_DEAD)

    # ---------- 固定老师（训练用示范者；不算模型规则）----------
    def _teacher_action(self, world, me):
        c = me
        if TEACHER_OBS:
            return self._teacher_action_obs(world, me)
        if c.carrying is not None:
            dx, dy = world.nest_xy[0] - c.x, world.nest_xy[1] - c.y
            if dx > world.w / 2:
                dx -= world.w
            elif dx < -world.w / 2:
                dx += world.w
            if dy > world.h / 2:
                dy -= world.h
            elif dy < -world.h / 2:
                dy += world.h
            ang = (math.atan2(dy, dx) - c.heading + math.pi) % (2 * math.pi) - math.pi
            if abs(ang) < 0.18:
                return "F"
            return "R" if ang > 0 else "L"
        # 空手：找最近食物（用世界坐标；示范者是上帝视角）
        best = None
        bd = 1e9
        for d in world.dots:
            if not d.alive:
                continue
            if d.kind == "food":
                dd = math.hypot(d.x - c.x, d.y - c.y)
                if dd < bd:
                    bd = dd
                    best = d
        if best is None:
            return "F"
        dx, dy = best.x - c.x, best.y - c.y
        if dx > world.w / 2:
            dx -= world.w
        elif dx < -world.w / 2:
            dx += world.w
        if dy > world.h / 2:
            dy -= world.h
        elif dy < -world.h / 2:
            dy += world.h
        dist = math.hypot(dx, dy)
        ang = (math.atan2(dy, dx) - c.heading + math.pi) % (2 * math.pi) - math.pi
        if not c.hungry():
            # 饱食：靠近就夹（触发夹住后下一拍会带回巢）
            if dist < c.r + best.r + 12 and not c.clamp:
                return "G"
        if abs(ang) < 0.18:
            return "F"
        return "R" if ang > 0 else "L"
