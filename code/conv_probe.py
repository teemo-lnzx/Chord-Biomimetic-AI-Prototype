"""线 1：固定卷积 + 池化（无学习）的先天节点（特征节点）→ 图（无梯度版本）

目的：检验"卷积共享核 + 池化"能不能带来**位置泛化**——
  在“右侧某个像素看到绿色 → 右转”的少量经历下，绿色出现在**没见过的右侧像素**时，
  首步是否仍选右转（换位置仍认得）。
对照：只用原始像素节点（无卷积/池化）→ 换位置就是新 key，应该转不过去。

实现（全部纯 python，不依赖 numpy）：
  - 输入：10 像素 × 3 通道（RGB 强度）
  - 卷积核（固定、共享、k=3）：4 个通道
      c0 = R−G, c1 = G−R, c2 = B−(R+G)/2, c3 = 亮度
    每个位置 i 的卷积 = 窗口 [i-1, i, i+1] 的平均（局部感受野 + 权值共享）
  - 池化：
      位置无关：每个卷积分支 max over 10 个位置 → “这种特征在不在视野里”（4 个节点）
      方向粗分：把 10 格分 3 段（左/中/右），每段 max → 该特征在左/中/右（12 个节点）
用法：python conv_probe.py
"""
from framework import Net, KIND_SMELL, KIND_MOTOR, KIND_REWARD


NPIX = 10
CH = 4


def conv_features(px):
    """px: list of 10 (r,g,b) -> 返回 (pooled[4], by_dir[3][4])，都是 0..1 的数。"""
    # 每个位置上的 4 个通道
    maps = []
    for r, g, b in px:
        maps.append([max(0.0, r - g), max(0.0, g - r), max(0.0, b - (r + g) / 2),
                     0.299 * r + 0.587 * g + 0.114 * b])
    # 卷积：窗口 3 平均（局部感受野 + 共享核）
    conv = []
    for i in range(NPIX):
        acc = [0.0] * CH
        for w in (-1, 0, 1):
            j = min(NPIX - 1, max(0, i + w))
            for c in range(CH):
                acc[c] = max(acc[c], maps[j][c])     # 局部感受野内的 max 池化（不像平均那样被摊薄）
        conv.append(acc)
    # 池化：位置无关（max over 位置）
    pooled = [max(conv[i][c] for i in range(NPIX)) for c in range(CH)]
    # 池化：方向粗分（3 段，段内“求和”而不是 max）
    #   max 在点跨两段时两段并列（偏左和正对都是 L=M），方向分不出来；
    #   段内求和随偏角连续变化：偏左 L 大、正对 M 大、偏右 R 大 → 方向可辨。
    seg = [conv[0:3], conv[3:7], conv[7:10]]
    by_dir = [[sum(s[i][c] for i in range(len(s))) for c in range(CH)] for s in seg]
    return pooled, by_dir


class ConvFeatureNet:
    """固定卷积先天节点（特征节点，无学习）。"""

    def __init__(self, net: Net, th=0.12):
        self.net = net
        self.th = th
        def NN(kind, label):
            got = net.signal_nodes.get((kind, label))
            if got is not None:
                return got
            return net.new_node(kind, label)
        self.pool = [NN(KIND_SMELL, "f%d" % c) for c in range(CH)]            # 位置无关
        self.bydir = {(d, c): NN(KIND_SMELL, "f%s%d" % (d, c))
                      for d in "LMR" for c in range(CH)}                      # 方向粗分

    def seeds(self, px):
        pooled, by_dir = conv_features(px)
        out = {}
        for c, v in enumerate(pooled):
            if v >= self.th:
                out[self.pool[c]] = min(1.0, round(v, 3))
        for di, d in enumerate("LMR"):
            for c, v in enumerate(by_dir[di]):
                if v >= self.th:
                    out[self.bydir[(d, c)]] = min(1.0, round(v, 3))
        return out


def run(mode, n_seeds=30):
    """mode='raw'：只用像素节点；'conv'：用卷积/池化的先天节点（特征节点）。
    经历：右侧像素 8 看到绿色 -> 右转（奖）；右侧像素 9 看到绿色 -> 右转（奖）；
    测试：绿色出现在右侧像素 7（没见过的位置）-> 首步是否选 R。
    """
    ok = 0
    for k in range(n_seeds):
        net = Net(hops=5, decay=0.75, beam=32)
        M = {d: net.new_node(KIND_MOTOR, d) for d in "LRFB"}
        rw = net.new_node(KIND_REWARD, "奖")
        if mode == "raw":
            pix = {(i, c): net.new_node(KIND_SMELL, "p%d%s" % (i, c))
                   for i in range(NPIX) for c in "RGB"}
        else:
            cf = ConvFeatureNet(net)
        def feats(px):
            if mode == "raw":
                return {pix[(i, c)]: v for i in range(NPIX)
                        for c, v in zip("RGB", px[i]) if v >= 0.12}
            return cf.seeds(px)
        G = (0.15, 0.85, 0.25)
        dark = (0.0, 0.0, 0.0)
        # 经历 1、2：绿色在像素 8、9 → 右转
        for pos in (8, 9):
            px = [dark] * NPIX
            px[pos] = G
            f = feats(px)
            s, _ = net.situ_node(("raw" if mode == "raw" else "conv") + "%d" % pos,
                                 "情%d" % pos, members=list(f.keys()), level=0)
            net.add_edge(s, M["R"])
            net.add_edge(s, rw)
        # 测试：绿色在像素 7（右侧、没经历过的位置）
        px = [dark] * NPIX
        px[7] = G
        f = feats(px)
        seeds = {n: 1.0 for n in f}
        path, motor, work = net.seq_walk(seeds, 0, layer="step")
        got = net.label[motor] if motor is not None else None
        if got == "R":
            ok += 1
    return ok


if __name__ == "__main__":
    for mode in ("raw", "conv"):
        ok = run(mode, 30)
        print("%-5s 未见位置(像素7)首步选对 R: %2d/30" % (mode, ok))
