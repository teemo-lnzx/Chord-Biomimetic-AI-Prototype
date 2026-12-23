"""螃蟹 · 6 种子对照（L1 饥饿搬运任务）

用法：python exp_crab.py [config ...]
配置：base / chain / hops3 / beam4 / multi
输出：教学(吃/进巢/毒) + 自主(吃/进巢/夹/毒) + 节点/边/耗时
"""
import random
import sys
import os
import time
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import framework
import crab as crab_mod
from framework import Net
from crab import Crab
from world import World

SEEDS = (7, 11, 23, 31, 41, 43)
TRAIN_N = 24000
AUTO_N = 16000


def _apply(cfg):
    framework.SOFT_SIM = True
    crab_mod.SEQ_HOPS = 6
    crab_mod.SEQ_BEAM = 6
    crab_mod.CREDIT_CHAIN = False
    crab_mod.CREDIT_N = 24
    crab_mod.CREDIT_DECAY = 0.85
    crab_mod.EXPLORE_P = 0.12
    crab_mod.EXPLORE_P_ALWAYS = 0.02
    crab_mod.TRAIN_ONLY_OUTCOME = False
    crab_mod.TRAIN_LR = 0.25
    crab_mod.TRAIN_LR_ZERO = None
    crab_mod.KEY_MODE = "old"
    crab_mod.GOAL_BINS = 5
    crab_mod.GOAL_FUZZY = True
    crab_mod.OLF_DIR = False
    crab_mod.TEACH_TRAIN = False
    crab_mod.TEACH_CONTRAST = False
    crab_mod.TRAIN_OUTCOME_IN_TEACH = True
    crab_mod.TEACH_LR = 0.25
    crab_mod.TEACHER_OBS = False
    crab_mod.TEACH_DEAD = 0.16
    crab_mod.TEACH_HYST = 0.30
    crab_mod.TEACH_SPIN_LOCK = 90
    crab_mod.OLF_BINS = 3
    crab_mod.PREV_TAG = False
    crab_mod.MULTI_LANE = False
    crab_mod.MULTI_MODE = "score"
    crab_mod.MOTION_LANE = False
    crab_mod.MOTION_SINGLE = False
    framework.OUTCOME_W = 0.30
    framework.SRC_GROUP = False      # 对照基线默认关（程序默认开；sg/sgp 显式打开）
    framework.SRC_GROUP_MIN = 2
    framework.SRC_GROUP_SIM = 0.60
    framework.SRC_GROUP_REUSE = 2
    crab_mod.AUTO_TRAIN = True
    crab_mod.SHORT_MEM = False       # 短期记忆（定时 prune_old 删老帧）
    crab_mod.PRUNE_STALE = 10000
    crab_mod.PRUNE_MIN_FOCUS = 3
    crab_mod.PRUNE_EVERY = 2000
    if cfg == "base":
        pass
    elif cfg == "onlyout":
        crab_mod.TRAIN_ONLY_OUTCOME = True
    elif cfg == "chain":
        crab_mod.CREDIT_CHAIN = True
    elif cfg == "chain60":
        crab_mod.CREDIT_CHAIN = True
        crab_mod.CREDIT_N = 60
        crab_mod.CREDIT_DECAY = 0.95
    elif cfg == "only_chain":
        crab_mod.CREDIT_CHAIN = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
    elif cfg == "only_chain60":
        crab_mod.CREDIT_CHAIN = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.CREDIT_N = 60
        crab_mod.CREDIT_DECAY = 0.95
    elif cfg == "onlyout5":
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TRAIN_LR = 0.5
    elif cfg == "onlyout3":
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TRAIN_LR = 0.35
    elif cfg == "lr5":
        crab_mod.TRAIN_LR = 0.5
    elif cfg == "chain_n8":
        crab_mod.CREDIT_CHAIN = True
        crab_mod.CREDIT_N = 8
    elif cfg == "obs":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.SEQ_HOPS = 1
    elif cfg == "obs2":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
    elif cfg == "obs3":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
    elif cfg == "obs3o5":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
        crab_mod.OLF_BINS = 5
    elif cfg == "obs3o5mo":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
        crab_mod.OLF_BINS = 5
        crab_mod.MOTION_LANE = True
    elif cfg == "obs3o5iso":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
        crab_mod.OLF_BINS = 5
        crab_mod.MOTION_LANE = True
        crab_mod.MULTI_LANE = True
        crab_mod.MULTI_MODE = "isolated"
    elif cfg == "obs3o5ms":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
        crab_mod.OLF_BINS = 5
        crab_mod.MOTION_LANE = True
        crab_mod.MOTION_SINGLE = True
    elif cfg == "obs_chain":
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.SEQ_HOPS = 1
        crab_mod.CREDIT_CHAIN = True
        crab_mod.CREDIT_N = 60
        crab_mod.CREDIT_DECAY = 0.95
    elif cfg == "sgp":
        # obs3o5 + 来源拆组(SRC_GROUP) + 短期记忆(修复后)
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
        crab_mod.OLF_BINS = 5
        framework.SRC_GROUP = True
        crab_mod.SHORT_MEM = True
    elif cfg in ("sg", "sg1", "sg0"):
        # 统一基于 obs3o5：帧成员按来源先拆组再连帧（SRC_GROUP）
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
        crab_mod.OLF_BINS = 5
        framework.SRC_GROUP = True
        if cfg == "sg1":
            framework.SRC_GROUP_REUSE = 1     # 见一次就建组（不要求复现）
        elif cfg == "sg0":
            framework.SRC_GROUP_MIN = 99      # 不拆组（对照，应等同 obs3o5）
    elif cfg == "obs3o5p":
        # obs3o5 + 短期记忆（修复后：situ_node 出现即记 recency）
        crab_mod.KEY_MODE = "goal"
        crab_mod.GOAL_FUZZY = False
        crab_mod.OLF_DIR = True
        crab_mod.TRAIN_ONLY_OUTCOME = True
        crab_mod.TEACH_CONTRAST = True
        crab_mod.TRAIN_OUTCOME_IN_TEACH = False
        crab_mod.TEACH_LR = 0.05
        crab_mod.TEACHER_OBS = True
        crab_mod.TEACH_DEAD = 0.26
        crab_mod.TEACH_HYST = 0.45
        crab_mod.SEQ_HOPS = 1
        crab_mod.PREV_TAG = "side"
        crab_mod.OLF_BINS = 5
        crab_mod.SHORT_MEM = True
    elif cfg == "hops3":
        crab_mod.SEQ_HOPS = 3
    elif cfg == "beam4":
        crab_mod.SEQ_BEAM = 4
    else:
        raise ValueError("unknown cfg " + cfg)


def run(seed, cfg):
    _apply(cfg)
    w = World(seed=seed)
    net = Net(hops=6, decay=0.75, max_nodes=30000, beam=6)
    c = Crab(net, rng=random.Random(seed * 7 + 1))
    for t in range(TRAIN_N):
        w.step(1 / 60)
        c.tick(w, w.critter, t, 1 / 60)
    tr = (w.eaten, w.placed, w.hits)
    crab_mod.AUTO_TRAIN = False
    grabs = 0
    for t in range(TRAIN_N, TRAIN_N + AUTO_N):
        before_carry = w.critter.carrying is None
        w.step(1 / 60)
        c.tick(w, w.critter, t, 1 / 60)
        if before_carry and w.critter.carrying is not None:
            grabs += 1
    ae = w.eaten - tr[0]
    ap = w.placed - tr[1]
    ah = w.hits - tr[2]
    n_sit = sum(1 for k in net.kind.values() if k == "situation")
    return seed, cfg, ae, ap, grabs, ah, tr, n_sit, net.edges, getattr(c, "prune_total", 0)


def one(args):
    seed, cfg = args
    t0 = time.time()
    r = run(seed, cfg)
    return r, time.time() - t0


def main():
    cfgs = sys.argv[1:] or ["base", "chain"]
    tasks = [(s, cfg) for cfg in cfgs for s in SEEDS]
    t0 = time.time()
    with mp.Pool(min(8, len(tasks))) as pool:
        results = pool.map(_unpack, tasks)
    rows = {}
    for (r, dt) in results:
        rows.setdefault(r[1], []).append(r)
    print("== 螃蟹 L1（教学 %d 拍 → 自主 %d 拍，%d 种子）==" % (TRAIN_N, AUTO_N, len(SEEDS)))
    for cfg in cfgs:
        rs = rows.get(cfg, [])
        if not rs:
            continue
        ae = sum(r[2] for r in rs)
        ap = sum(r[3] for r in rs)
        gr = sum(r[4] for r in rs)
        ah = sum(r[5] for r in rs)
        print("%-9s 自主吃食物 %3d | 进巢 %3d | 夹住 %3d | 中毒 %3d | 节点 %d | 边 %d" % (
            cfg, ae, ap, gr, ah, max(r[7] for r in rs), max(r[8] for r in rs)))
        if any(len(r) > 9 and r[9] for r in rs):
            print("   短期记忆累计删 %d" % sum(r[9] for r in rs))
        print("   逐种子: " + "  ".join("%d:%d/%d进/%d夹/%d毒" % (r[0], r[2], r[3], r[4], r[5]) for r in rs))
        print("   教学(合计): 吃 %d 进巢 %d 毒 %d" % (
            sum(r[6][0] for r in rs), sum(r[6][1] for r in rs), sum(r[6][2] for r in rs)))
    print("耗时 %.1fs" % (time.time() - t0))


def _unpack(args):
    return one(args)


if __name__ == "__main__":
    main()
