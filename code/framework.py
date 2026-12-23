"""和弦 · 极简框架内核（多路 LLM 交叉架构版）

  - 一张图：只有节点和边。所有输入都只是"点亮一组节点"，不分通道。
  两条实际在用的子网：
      val  （效价网）：奖/痛 ↔ 帧节点
      step （主路）  ：帧 ↔ 动作、帧 ↔ 帧（顺序）、帧 ↔ 先天节点
  - 效价网先算：valence_field 只沿 val 边走 1 跳 → (boost, suppress)
  - 序列选路：seq_walk 在主网(step)上逐位生成一条有序链（beam search），
              效价算出的 boost 拼进候选强度、suppress 剔除候选
  - 奖惩只写边：吃到 → 奖↔结果帧；中毒 → 痛↔结果帧（不连动作节点、不建步节点）
  - 线有权重（可训练）：每条线带一个连接强度 w（有向，默认 1.0），走线时乘上它；
    实际结果 − 预期 → 沿走过的那条链强化 / 削弱（LLM 式训练，不再是“只长线不调强”）
"""

from collections import defaultdict, deque
import random

KIND_SMELL = "smell"
KIND_MOTOR = "motor"
KIND_REWARD = "reward"
KIND_PAIN = "pain"
KIND_SITU = "situation"
KIND_GROUP = "group"       # 来源组节点：帧成员按“来源”先拆成组，组再连到帧（SRC_GROUP 开关）
SRC_GROUP = True           # 帧成员按来源先拆组再连帧（默认开；单成员来源仍直连）
SRC_GROUP_MIN = 2          # 某来源的成员数 >= 它才拆成组节点（否则直连到帧）
SRC_GROUP_SIM = 0.60       # 组节点复用门槛：同来源里共享成员 Jaccard >= 它复用已有组节点
SRC_GROUP_REUSE = 2        # 复现门槛：同一(来源,成员集合)在第 >= 它个不同帧出现才建组（只出现一次就直连）
NODE_SRC_BOOST = 1.25     # 效价网 boost 命中节点时，候选强度乘这个系数（当次量，不入网、不是权重）
OUTCOME_W = 0.30          # 结局预测加权：整链 ×(1+OUTCOME_W·预期)（预期由线权导出，∈(-1,1)）
SOFT_SIM = True           # 连续相似：帧节点对成员给“软连接”（按共有成员比例），代替只存一个 Jaccard 门槛
SIM_W_LO, SIM_W_HI = 0.35, 1.0   # 软连接线权的上下限
SOFT_SIM_MIN = 0.25       # 相似度低于它就不连（纯噪声）
PAIN_SUP_TH = 0.30        # “痛”节点亮着的强度门槛：低于它不产生抑制
FUZZY_MATCH = True        # 模糊匹配：新场景与已有帧节点“够像”就复用，不新建
FUZZY_SIM = 0.60          # 相似度门槛：共有特征 / 并集特征 >= 这个值就复用（Jaccard）
FUZZY_CANDS = 8           # 只对“共享成员最多的前 N 个候选”算相似度（倒排索引取候选，不扫全表）
W_MIN, W_MAX = 0.05, 8.0  # 线权重的上下限（有向；训练时乘性更新，不越界）
def _edge_layer(net, u, v):
    """边归哪张子网：任一端是奖/痛 = 效价网(val)；其余 = 主网(step)。"""
    ku, kv = net.kind.get(u), net.kind.get(v)
    if ku in (KIND_REWARD, KIND_PAIN) or kv in (KIND_REWARD, KIND_PAIN):
        return "val"
    return "step"


class Net:
    def __init__(self, hops=5, decay=0.75, max_nodes=30000, beam=32):
        self.hops = hops
        self.decay = decay
        self.max_nodes = max_nodes
        self.beam = beam

        self.adj = defaultdict(set)
        self.w = {}                          # (u, v) -> 有向线权重（默认 1.0），训练可改
        self.layers = {nm: defaultdict(set) for nm in ("step", "val")}
        self.kind = {}
        self.label = {}
        self.next_id = 0
        self.signal_nodes = {}      # (kind, label) -> nid：同类同名的先天节点全网共用（多只共网）
        self.edges = 0
        self.situations = {}
        self.log = deque(maxlen=400000)     # 顺序日志：每 tick 一条 (tick, 帧节点, 动作, 常变)
        self.recency = {}
        self._last_situ = None
        self.level = {}                      # 帧节点 -> 层号：0 表层、1 中层、2 高层
        self.focus = defaultdict(int)        # 注意力焦点计数：进入前 K 的次数
        self.seq_next = defaultdict(set)     # 帧 -> 后继帧（按时间方向的顺序边，结果帧也靠它找）
        # 模糊匹配倒排索引：成员先天节点 -> 含它的帧节点；帧节点 -> 自己的成员集合
        self._tok_inv = defaultdict(set)
        self._situ_tok = {}
        self.marked = set()                  # 只标记不删：被判定“没用”的帧节点（供观察）
        self.soft = set()                    # 连续相似的软连边（有向 (u,v)）：不算“已训练”，删点/训练时可清
        self.groups = {}                     # 来源组节点 -> 成员集合（SRC_GROUP 开关）
        self._grp_inv = defaultdict(set)     # 先天成员 -> 含它的组节点集合（组节点模糊复用）
        self._grp_src = {}                   # 组节点 -> 来源名
        self._grp_key = {}                   # (来源, 成员集合) -> 在多少个不同帧 {帧id} 里见过（复现门槛）
        self._grp_done = {}                   # 帧节点 -> 上次已连好的成员集合（同成员不重复走分组逻辑）
        self._grp_tick = {}                   # 组节点 -> 上次被帧挂靠的 tick（回收用）

    def new_node(self, kind, label):
        nid = self.next_id
        self.next_id += 1
        self.kind[nid] = kind
        self.label[nid] = label
        if kind not in (KIND_SITU, KIND_GROUP):
            self.signal_nodes.setdefault((kind, label), nid)   # 同类同名的先天节点共用同一号
        return nid

    def add_edge(self, u, v):
        if u is None or v is None or u == v:
            return False
        if v in self.adj[u]:
            return False
        self.adj[u].add(v)
        self.adj[v].add(u)
        self.edges += 1
        self.w.setdefault((u, v), 1.0)
        self.w.setdefault((v, u), 1.0)
        _L = self.layers[_edge_layer(self, u, v)]
        _L[u].add(v)
        _L[v].add(u)
        return True

    def expected(self, u, v):
        """线 (u→v) 的“预期结局”：由训练出来的线权导出，∈(-1, 1)。
        w=1 → 0（没预期）；w>1 → 偏奖；w<1 → 偏痛。值能升能降（线权可被训练改）。"""
        w = self.w.get((u, v), 1.0)
        return (w - 1.0) / (w + 1.0)

    def train_edge(self, u, v, actual, lr):
        """训练一条线：delta = 实际(吃+1 / 毒-1 / 没发生0) − 预期(由线权导出)。
        delta>0 强化、delta<0 削弱（乘性，夹在 [W_MIN, W_MAX]）。返回 (delta, 新线权)。"""
        if u is None or v is None or u == v or v not in self.adj.get(u, ()):
            return 0.0, 1.0
        w = self.w.get((u, v), 1.0)
        delta = actual - self.expected(u, v)
        if delta:
            w = max(W_MIN, min(W_MAX, w * (1.0 + lr * delta)))
            self.w[(u, v)] = w
            self.soft.discard((u, v))
            self.soft.discard((v, u))
        return delta, w

    def src_of(self, m):
        """先天节点归哪一来源（只按节点名判来源，不看语义/规则）：
        视-带 / 视-段 / 视-池 / 嗅-向 / 嗅-强 / 触 / 动 / 态；不是先天节点归 “先天”。"""
        lab = self.label.get(m, "")
        if self.kind.get(m) != KIND_SMELL:
            return "先天"
        if lab.startswith("cvV"):
            return "视-带"
        if lab.startswith("cv"):
            return "视-段" if len(lab) == 4 else "视-池"
        if lab.startswith("气"):
            if len(lab) == 3 and lab[-1] in "LMR01234":
                return "嗅-向"
            return "嗅-强"
        if lab.startswith("触"):
            return "触"
        if lab.startswith("变") or lab == "动":
            return "动"
        if lab in ("钳合", "夹物", "饥饿"):
            return "态"
        return "先天"

    def _find_group(self, src, ms):
        """同来源里找已存在的组节点：共享成员 Jaccard >= SRC_GROUP_SIM 里最像的那个。"""
        mset = set(ms)
        cnt = {}
        for m in ms:
            for g in self._grp_inv.get(m, ()):
                if self._grp_src.get(g) == src:
                    cnt[g] = cnt.get(g, 0) + 1
        best, bs = None, 0.0
        for g in cnt:
            gm = self.groups.get(g, ())
            sim = len(mset & gm) / float(len(mset | gm) or 1)
            if sim >= SRC_GROUP_SIM and sim > bs:
                best, bs = g, sim
        return best

    def _new_group(self, src, ms):
        if self.next_id >= self.max_nodes:
            return None
        g = self.new_node(KIND_GROUP, "组-" + src)
        self.groups[g] = set(ms)
        self._grp_src[g] = src
        for m in ms:
            self.add_edge(g, m)
            self._grp_inv[m].add(g)
        return g

    def _link_members(self, nid, members, tick=None):
        """帧节点连回成员：SRC_GROUP 关 = 全部直连；开 = 按来源拆组（同来源 >= SRC_GROUP_MIN 个
        成员且该模式在第 >= SRC_GROUP_REUSE 个不同帧出现 → 先建/复用组节点，组再连到帧；
        单成员来源与没复现过的模式仍直连）。同帧同成员集合只走一次（建过组就不再重连）。"""
        if not SRC_GROUP:
            for m in members:
                self.add_edge(nid, m)
            return
        mset = frozenset(members)
        if self._grp_done.get(nid) == mset:
            return
        self._grp_done[nid] = mset
        by = defaultdict(list)
        for m in members:
            by[self.src_of(m)].append(m)
        for src, ms in by.items():
            ms = tuple(sorted(ms))
            if len(ms) < SRC_GROUP_MIN:
                for m in ms:
                    self.add_edge(nid, m)
                continue
            seen = self._grp_key.setdefault((src, ms), set())
            seen.add(nid)
            g = self._find_group(src, ms)
            if g is None and len(seen) >= SRC_GROUP_REUSE:
                g = self._new_group(src, ms)
            if g is not None:
                gm = self.groups.setdefault(g, set())
                for m in ms:
                    if m not in gm:
                        self.add_edge(g, m)
                        self._grp_inv[m].add(g)
                    gm.add(m)
                self.add_edge(nid, g)
                if tick is not None:
                    self._grp_tick[g] = tick
            else:
                for m in ms:
                    self.add_edge(nid, m)

    def situ_node(self, key, label="情", members=None, level=0, fuzzy=True, tick=None):
        """帧节点 = 一组输入的固定组合；建点时把边连回由来的先天节点。
        FUZZY_MATCH：精确 key 找不到时，先在倒排索引里取共享成员最多的候选，
        相似度 >= FUZZY_SIM 就复用该帧节点并补连成员，否则新建。
        SOFT_SIM：新建（或复用）时，额外按“共享成员比例”给最相似的若干已有帧节点
        加软连接（线权 = 映射后的相似度），让相似度是连续的而不是一个开关。
        返回 (nid, created)。"""
        nid = self.situations.get(key)
        if nid is not None:
            if members:
                if SRC_GROUP:
                    self._link_members(nid, members, tick=tick)
                else:
                    for m in members:
                        self.add_edge(nid, m)
            if tick is not None:
                self.recency[nid] = tick     # 当拍出现 = 活跃（短期记忆别删它）
            return nid, False
        if fuzzy and FUZZY_MATCH and members:
            _cand = None
            _cand_n = 0
            _count = {}
            for m in members:
                for s in self._tok_inv.get(m, ()):
                    _count[s] = _count.get(s, 0) + 1
            if _count:
                _top = sorted(_count.items(), key=lambda kv: -kv[1])[:FUZZY_CANDS]
                _mv = set(members)
                for s, _n in _top:
                    _sv = self._situ_tok.get(s, ())
                    if not _sv:
                        continue
                    _sim = len(_mv & _sv) / float(len(_mv | _sv) or 1)
                    if _sim >= FUZZY_SIM and (_cand is None or _sim > _cand_n):
                        _cand, _cand_n = s, _sim
            if _cand is not None:
                if SRC_GROUP:
                    self._link_members(_cand, members, tick=tick)
                    for m in members:
                        self._tok_inv.setdefault(m, set()).add(_cand)
                        self._situ_tok.setdefault(_cand, set()).add(m)
                else:
                    for m in members:
                        self.add_edge(_cand, m)
                        self._tok_inv.setdefault(m, set()).add(_cand)
                        self._situ_tok.setdefault(_cand, set()).add(m)
                if tick is not None:
                    self.recency[_cand] = tick
                return _cand, False
        if self.next_id >= self.max_nodes:
            return None, False
        nid = self.new_node(KIND_SITU, label)
        self.level[nid] = level
        self.situations[key] = nid
        if members:
            if SRC_GROUP:
                self._link_members(nid, members, tick=tick)
            else:
                for m in members:
                    self.add_edge(nid, m)
            for m in members:
                self._tok_inv.setdefault(m, set()).add(nid)
            self._situ_tok[nid] = set(members)
            if SOFT_SIM:
                self._soft_link(nid, members)
        if tick is not None:
            self.recency[nid] = tick
        return nid, True

    def del_edge(self, u, v):
        """删一条无向边（连同两个方向的线权/分层/索引里的记录）。"""
        if u is None or v is None or v not in self.adj.get(u, ()):
            return False
        self.adj[u].discard(v)
        self.adj[v].discard(u)
        self.w.pop((u, v), None)
        self.w.pop((v, u), None)
        for L in self.layers.values():
            L[u].discard(v)
            L[v].discard(u)
        self.seq_next[u].discard(v)
        self.seq_next[v].discard(u)
        self.soft.discard((u, v))
        self.soft.discard((v, u))
        self.edges -= 1
        return True

    def _soft_link(self, nid, members):
        """连续相似（给新帧节点）：按“共享成员比例”连到最相似的几个已有帧节点。
        线权 = 1 − (1−sim)^2 映射到 [SIM_W_LO, SIM_W_HI]，相似度越高线权越大；
        已有的线不动（不覆盖训练过的线权）。"""
        mv = set(members)
        if not mv:
            return
        cnt = {}
        for m in mv:
            for s in self._tok_inv.get(m, ()):
                if s != nid:
                    cnt[s] = cnt.get(s, 0) + 1
        if not cnt:
            return
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:FUZZY_CANDS]
        for s, _n in top:
            sv = self._situ_tok.get(s)
            if not sv:
                continue
            sim = len(mv & sv) / float(len(mv | sv) or 1)
            if sim < SOFT_SIM_MIN:
                continue
            if s not in self.adj.get(nid, ()):
                self.add_edge(nid, s)
                w_sim = SIM_W_LO + (SIM_W_HI - SIM_W_LO) * (sim ** 2)
                self.w[(nid, s)] = w_sim
                self.w[(s, nid)] = w_sim
                self.soft.add((nid, s))
                self.soft.add((s, nid))

    def record(self, tick, situ, act, danger_flag=False):
        """按时间顺序写日志；相邻两个帧节点之间长出一条边（时序固化成结构）。"""
        if situ is None:
            return
        self.log.append((tick, situ, act, danger_flag))
        if self._last_situ is not None and self._last_situ != situ:
            self.add_edge(self._last_situ, situ)
            self.seq_next[self._last_situ].add(situ)
        self._last_situ = situ

    def valence_field(self, seeds, hops=1):
        """效价子网单独先算：输入=当次亮着的奖/痛节点，只沿 val 边扩散；
        输出 (boost{节点: 强度}, suppress 集合)。主路不读 val 边，只吃这一路的输出。"""
        val = self.layers["val"]
        boost, sup = {}, set()
        pos = {}
        for n, s in seeds.items():
            kd = self.kind.get(n)
            if kd == KIND_REWARD and s > 0:
                pos[n] = float(s)
            elif kd == KIND_PAIN and s >= PAIN_SUP_TH:
                for v in val.get(n, ()):
                    if v != n:
                        sup.add(v)
        for _ in range(max(0, int(hops))):
            nxt = {}
            for u, sv in pos.items():
                for v in val.get(u, ()):
                    if v == u:
                        continue
                    nv = sv * self.decay * self.w.get((u, v), 1.0)
                    if nv > boost.get(v, 0.0):
                        boost[v] = nv
                    if nv > nxt.get(v, 0.0):
                        nxt[v] = nv
            pos = nxt or {}
        return boost, sup

    def seq_walk(self, seeds, tick, avoid=None, hops=None, beam=None, rng=None,
                 layer=None, suppress=None, boost=None, allow_outcome=False,
                 edge_ok=None):
        """序列式选路（LLM 式）：逐位生成一条有序链；beam>1 保留多条前缀并行（beam search）。

        每步给每条前缀扩展邻居、打分，保留前 beam 条不同前缀；到达动作节点即记为终态候选。
        上下文 = 前缀里的节点；visited 只防同一条链绕回自己。
        效价网的输出作为输入拼进来：boost 命中的节点强度 ×NODE_SRC_BOOST，suppress 里的节点不选。
        allow_outcome=True：线权即预测——走到动作时，看线 (前一帧→动作) 训练后的线权导出
          的预期结局 e∈(-1,1)（w=1→0 无信息，w>1→偏奖，w<1→偏痛），整链乘 ×(1+OUTCOME_W·e)。
        edge_ok(u, v)：可选的边过滤（多路交叉用：某一路只走某类边）。
        返回 (chain, motor, work)；最近一次走到动作节点的终态候选留在 self._last_terms。
        """
        live = {}
        for n, s in seeds.items():
            if n is not None and s > 0:
                live[n] = float(s)
        self._last_terms = []
        if not live:
            return [], None, []

        adj = self.adj if not layer else (layer if isinstance(layer, dict) else self.layers[layer])
        decay = self.decay
        kind = self.kind
        recency = self.recency
        edge_w = self.w
        avoid = avoid or set()
        hops = self.hops if hops is None else hops
        beam = max(1, int(self.beam if beam is None else beam))
        if rng is None:
            rng = random.Random(0)

        def _predict(par, v):
            """候选动作的“预测结局”：由线 (par→v) 的训练后线权导出 ∈(-1, 1)。
            线权 1 → 预期 0（无信息）；线权>1 → 偏奖；<1 → 偏痛。返回整链乘数。"""
            if not allow_outcome or par is None:
                return 1.0
            return 1.0 + OUTCOME_W * self.expected(par, v)

        def _expand(node, score, visited):
            """从某个节点向外扩展一步：返回 [(v, sc), ...]。有线权就乘线权（有向 u->v）。"""
            out = []
            nbrs = adj.get(node)
            if not nbrs:
                return out
            share = score * decay
            for v in nbrs:
                if v in visited or (suppress and v in suppress):
                    continue
                if edge_ok is not None and not edge_ok(node, v):
                    continue
                sh = share * edge_w.get((node, v), 1.0)
                if boost and v in boost:
                    sh = sh * NODE_SRC_BOOST
                out.append((v, sh))
            return out

        def _select(items):
            """从候选里取前 beam 条：并列不硬裁，优先保动作节点；并列时用 rng 打散。"""
            items = sorted(items, key=lambda kv: (kv[1], kind.get(kv[0]) == KIND_MOTOR), reverse=True)
            if len(items) <= beam:
                return items
            pick = []
            acts = [(v, sc) for v, sc in items if kind.get(v) == KIND_MOTOR and v not in avoid]
            if acts:
                best_act = max(sc for _, sc in acts)
                pick.append(next((v, sc) for v, sc in acts if sc == best_act))
            rest = [(v, sc) for v, sc in items if v not in [p[0] for p in pick]]
            rest.sort(key=lambda kv: (-kv[1], rng.random()))
            pick.extend(rest[: max(0, beam - len(pick))])
            return pick

        base_visited = set(live)
        best_first = {}         # v -> (score, 来源种子)
        for u, s in live.items():
            for v, sc in _expand(u, s, base_visited):
                if sc > best_first.get(v, (0.0, None))[0]:
                    best_first[v] = (sc, u)

        terminals = []          # [(score, chain, motor)]
        states = []
        for v, sc in _select([(v, p[0]) for v, p in best_first.items()]):
            par = best_first[v][1]
            ch = [(v, sc)]
            if kind.get(v) == KIND_MOTOR and v not in avoid:
                f = _predict(par, v)
                terminals.append((sc * f, ch, v))
                continue
            states.append({"chain": ch, "node": v, "score": sc,
                           "visited": base_visited | {v}})

        for _step in range(1, max(1, hops)):
            if not states:
                break
            ext = []            # [(v, sc, parent_state_index)]
            for si, st in enumerate(states):
                for v, sc in _expand(st["node"], st["score"], st["visited"]):
                    ext.append((v, sc, si))
            if not ext:
                break
            ext.sort(key=lambda x: (-x[1], rng.random()))
            nxt_states = []
            for v, sc, si in ext:
                st = states[si]
                ch = st["chain"] + [(v, sc)]
                if kind.get(v) == KIND_MOTOR and v not in avoid:
                    f = _predict(st["node"], v)
                    terminals.append((sc * f, ch, v))
                    continue
                if len(nxt_states) < beam:
                    nxt_states.append({"chain": ch, "node": v, "score": sc,
                                       "visited": st["visited"] | {v}})
            states = nxt_states

        # 收口：优先取“已到动作点”的候选里最强者；没有就取最强前缀（motor=None）
        self._last_terms = list(terminals)
        if terminals:
            bi = max(range(len(terminals)),
                     key=lambda i: (terminals[i][0], recency.get(terminals[i][2], -1)))
            sc, chain, motor = terminals[bi]
        else:
            motor = None
            chain = []
            if states:
                states.sort(key=lambda s: (s["score"], len(s["chain"])), reverse=True)
                chain = states[0]["chain"]
            elif best_first:
                chain = [next(iter(best_first.items()))]

        rec = self.recency
        foc = self.focus
        for n, sc in chain:
            rec[n] = tick
            foc[n] += 1
        work = [(n, sc) for n, sc in chain]
        return chain, motor, work

    def lane_walk(self, seeds, tick, edge_ok=None, stop_kind=None, hops=None, beam=None,
                  rng=None, suppress=None, boost=None):
        """多路交叉用：从这一路的种子出发，只沿 edge_ok 允许的边走（并行、各路独立），
        走 hops 步，返回 (best_node, best_score)；stop_kind 给出就只在那种节点里取最强
        （例如 KIND_SITU=只找“路口帧节点”），否则取任意非动作节点里最强。
        不写 recency/focus（选路阶段由上层统一记被选中的那条）。"""
        live = {}
        for n, s in seeds.items():
            if n is not None and s > 0:
                live[n] = float(s)
        if not live:
            return None, 0.0
        decay = self.decay
        kind = self.kind
        edge_w = self.w
        hops = 2 if hops is None else max(1, int(hops))
        beam = max(1, int(self.beam if beam is None else beam))
        if rng is None:
            rng = random.Random(0)
        suppress = suppress or ()

        best_n, best_s = None, -1.0
        frontier = []
        for n, s in live.items():
            kn = kind.get(n)
            if kn == KIND_MOTOR:
                continue
            # 起始种子即使在 stop_kind 之外，也要能先“走一步”去找路口（如感知→帧）
            frontier.append((s, n))
            if kn == stop_kind or (stop_kind is None and kn != KIND_MOTOR):
                if s > best_s:
                    best_n, best_s = n, s
        for _h in range(hops):
            if not frontier:
                break
            nxt = []
            for sc0, u in frontier:
                share = sc0 * decay
                for v in self.adj.get(u, ()):
                    if v in live or v in suppress or kind.get(v) == KIND_MOTOR:
                        continue
                    if edge_ok is not None and not edge_ok(u, v):
                        continue
                    sc = share * edge_w.get((u, v), 1.0)
                    if boost and v in boost:
                        sc *= NODE_SRC_BOOST
                    if stop_kind is None or kind.get(v) == stop_kind:
                        if sc > best_s:
                            best_n, best_s = v, sc
                        nxt.append((sc, v))
            nxt.sort(key=lambda t: (-t[0], rng.random()))
            if stop_kind is not None:
                # 命中路口后不再从这里往更远处继续（路口就是这一路的终点）
                nxt = [(s, n) for (s, n) in nxt if kind.get(n) != stop_kind]
            frontier = nxt[:beam]
        return best_n, max(0.0, best_s)

    def multi_walk(self, lanes, tick, rng=None, hops=None, beam=None,
                   suppress=None, boost=None, allow_outcome=False, mode="score",
                   action_from=True):
        """多路交叉并行选路（LLM 多段交叉架构）：
          1) 每一路（lane）各自独立并行走自己的边（只在自己的感知/记忆子图上），
             走到它最强的一个“路口帧节点”（stop_kind=KIND_SITU）；
          2) **交叉处只选节点、不相加**：把各路的路口节点放在一起，不合并分数，
             只挑一个胜出节点（按 mode：score=路口得分最高；confidence=路口→动作
             的把握度最高）；
          3) 胜出路口 → 动作：按该帧到各动作的线权（× 结局预期）取最强动作。
        lanes: list of (name, seeds_dict, edge_ok)
        返回 (winner_frame, winner_motor, info)
        """
        if mode == "isolated":
            # 按路隔离（history: 78/14 最有效）：每一路各自在自己的子图上完整走到
            # 动作节点，拿到 (归一化得分, 动作)；交叉处只比节点、不相加。
            res = []
            for name, lseeds, edge_ok in lanes:
                if not lseeds:
                    continue
                mx = max(lseeds.values()) or 1.0
                nl = {k: v / mx for k, v in lseeds.items()}
                chain, motor, work = self.seq_walk(
                    nl, tick, hops=hops, beam=beam, rng=rng, suppress=suppress,
                    boost=boost, allow_outcome=allow_outcome, edge_ok=edge_ok)
                terms = list(getattr(self, "_last_terms", ()) or ())
                if not terms:
                    continue
                terms.sort(key=lambda t: (t[0], self.recency.get(t[2], -1)), reverse=True)
                sc, _ch, m = terms[0]
                second = terms[1][0] if len(terms) > 1 else 0.0
                conf = (sc - second) / sc if sc > 1e-12 else 0.0
                res.append({"name": name, "frame": None, "score": sc, "motor": m,
                            "opts": [(t[0], t[2]) for t in terms[:3]], "conf": conf,
                            "act": sc, "chain": chain})
            info = {}
            for r in res:
                info[r["name"]] = {"frame": r["motor"], "label": self.label.get(r["motor"], "?"),
                                   "score": r["score"], "motor": r["motor"],
                                   "conf": r["conf"], "act": r["act"], "opts": []}
            if not res:
                return None, None, info
            if mode == "confidence":
                win = max(res, key=lambda r: (r["conf"], r["score"]))
            else:
                win = max(res, key=lambda r: (r["score"], r["conf"]))
            rec = self.recency
            if win.get("chain"):
                for n, _s in win["chain"]:
                    rec[n] = tick
            return win.get("chain") or [(win["motor"], win["score"])], win["motor"], info
        results = []
        for name, lseeds, edge_ok in lanes:
            if not lseeds:
                continue
            # 各路的种子尺度不同（记忆路 1.0 / 感知路 0.3）：先归一化到本路最强=1.0，
            # 这样交叉处比较的是“走一步后各路的相对强度”，而不是哪路种子数值大。
            mx = max(lseeds.values()) or 1.0
            nl = {k: v / mx for k, v in lseeds.items()}
            bn, bs = self.lane_walk(nl, tick, edge_ok=edge_ok, stop_kind=KIND_SITU,
                                    hops=hops, beam=beam, rng=rng, suppress=suppress,
                                    boost=boost)
            if bn is None:
                continue
            # 路口 → 动作：该帧连向各动作的线权（有向），× 结局预期
            opts = []
            for a in self.adj.get(bn, ()):
                if self.kind.get(a) != KIND_MOTOR:
                    continue
                if suppress and a in suppress:
                    continue
                sc = self.w.get((bn, a), 1.0)
                if allow_outcome:
                    sc *= 1.0 + OUTCOME_W * self.expected(bn, a)
                opts.append((sc, a))
            opts.sort(key=lambda t: (-t[0], t[1]))
            if not opts:
                continue
            top = opts[0][0]
            second = opts[1][0] if len(opts) > 1 else 0.0
            conf = (top - second) / top if top > 1e-12 else 0.0
            results.append({"name": name, "frame": bn, "score": bs,
                            "motor": opts[0][1], "opts": opts, "conf": conf,
                            "act": top})
        info = {}
        for r in results:
            info[r["name"]] = {"frame": r["frame"], "label": self.label.get(r["frame"], "?"),
                               "score": r["score"], "motor": r["motor"],
                               "conf": r["conf"], "act": r["act"],
                               "opts": [(self.label[a], round(s, 3)) for s, a in r["opts"][:3]]}
        if not results:
            return None, None, info
        if mode == "confidence":
            win = max(results, key=lambda r: (r["conf"], r["score"]))
        elif mode == "act":
            # 各路统一尺度：只比“该路口帧最强动作的线权”（与路种子数值无关）
            win = max(results, key=lambda r: (r["act"], r["conf"], r["score"]))
        else:
            win = max(results, key=lambda r: (r["score"], r["conf"]))
        if not action_from:
            return win["frame"], None, info
        rec = self.recency
        rec[win["frame"]] = tick
        return win["frame"], win["motor"], info

    def mark_useless(self, tick, stale=4000, min_focus=3, w_tol=0.02):
        """【只标记不删】找出“没用”的帧节点，供观察对照（不删节点、不改网）。

        一个帧节点被判“没用”要同时满足：
          1) 很久没被走到：recency 缺失或距 tick >= stale；
          2) 注意力很少进：focus < min_focus；
          3) 不连奖也不连痛（没有结局信息）；
          4) 所有出边的线权都还在 1 附近（从没被实际结果训练过）；
          5) 不是桥/叶子的唯一靠山：删了不会让别的节点变孤点。
        返回 dict（marked 集合 + 各类计数）。"""
        cand = {}
        marked = set()
        for n, kd in self.kind.items():
            if kd != KIND_SITU:
                continue
            last = self.recency.get(n)
            if last is not None and tick - last < stale:
                continue
            if self.focus.get(n, 0) >= min_focus:
                continue
            nbrs = self.adj.get(n, ())
            has_val = False
            untrained = True
            for x in nbrs:
                kx = self.kind.get(x)
                if kx in (KIND_REWARD, KIND_PAIN):
                    has_val = True
                    break
                wv = self.w.get((n, x), 1.0)
                wb = self.w.get((x, n), 1.0)
                # 条件④只看“被实际结果训练过”的线；连续相似的软连边（线权是相似度先验）不算训练
                if (n, x) in self.soft or (x, n) in self.soft:
                    continue
                if abs(wv - 1.0) > w_tol or abs(wb - 1.0) > w_tol:
                    untrained = False
                    break
            if has_val or not untrained:
                un = "有结局" if has_val else "已训练"
                cand[un] = cand.get(un, 0) + 1
                continue
            # 桥保护：邻居里若有“只有它一个邻居”的节点，删了会断网
            is_bridge = False
            for x in nbrs:
                ax = self.adj.get(x, ())
                if len(ax) == 1:
                    is_bridge = True
                    break
            if is_bridge:
                cand["桥"] = cand.get("桥", 0) + 1
                continue
            marked.add(n)
            cand["标记"] = cand.get("标记", 0) + 1
        self.marked = marked
        return {"tick": tick, "marked": marked, "n": len(marked),
                "cand": cand, "n_situ": sum(1 for kd in self.kind.values() if kd == KIND_SITU)}

    def dissolve_group(self, g):
        """拆掉一个来源组节点：还挂着它的帧改回直连组成员，再删组节点（回收）。"""
        if self.kind.get(g) != KIND_GROUP:
            return False
        gm = set(self.groups.get(g, ()))
        frames = [x for x in list(self.adj.get(g, ()))
                  if self.kind.get(x) == KIND_SITU]
        for x in frames:
            self.del_edge(x, g)
            self._grp_done.pop(x, None)     # 组解散后该帧改直连；下次再出现可按新规则重连
            for m in gm:
                if m != x:
                    self.add_edge(x, m)
        for m in list(self.adj.get(g, ())):
            self.del_edge(g, m)
        self.groups.pop(g, None)
        self._grp_src.pop(g, None)
        for m in gm:
            s = self._grp_inv.get(m)
            if s is not None:
                s.discard(g)
        self._drop_node(g)
        return True

    def prune_groups(self, tick, stale=20000, min_frames=2):
        """回收“没人共享”的来源组节点：挂在它上面的帧数 < min_frames 且很久没被挂靠
        → 解散（帧改回直连成员）。返回解散个数。"""
        n = 0
        for g in list(self.groups):
            if g not in self.kind:
                continue
            frames = [x for x in self.adj.get(g, ()) if self.kind.get(x) == KIND_SITU]
            if len(frames) >= min_frames:
                continue
            if tick - self._grp_tick.get(g, 0) < stale:
                continue
            if self.dissolve_group(g):
                n += 1
        return n

    def _drop_node(self, n):
        """把节点 n 从网里彻底抹掉：删掉它和它的边、线权、索引、各类表。"""
        if self.kind.get(n) in (KIND_GROUP,):
            gm = self.groups.pop(n, None)
            if gm:
                for m in gm:
                    s = self._grp_inv.get(m)
                    if s is not None:
                        s.discard(n)
            self._grp_src.pop(n, None)
        self._grp_done.pop(n, None)
        self._grp_tick.pop(n, None)
        # 帧被删后，_grp_key 里它登记过的“复现帧集合”也要摘掉（整组空了一并删键）
        for _k in list(self._grp_key.keys()):
            _s = self._grp_key.get(_k)
            if _s and n in _s:
                _s.discard(n)
                if not _s:
                    self._grp_key.pop(_k, None)
        if self._last_situ == n:
            self._last_situ = None
        nbrs = list(self.adj.get(n, ()))
        for x in nbrs:
            self.adj[x].discard(n)
            self.w.pop((n, x), None)
            self.w.pop((x, n), None)
            for L in self.layers.values():
                L[x].discard(n)
            self.seq_next[x].discard(n)
        self.adj.pop(n, None)
        for L in self.layers.values():
            L.pop(n, None)
        self.seq_next.pop(n, None)
        self.edges -= len(nbrs)
        self.kind.pop(n, None)
        self.label.pop(n, None)
        self.level.pop(n, None)
        self.focus.pop(n, None)
        self.recency.pop(n, None)
        mem = self._situ_tok.pop(n, None)
        if mem:
            for m in mem:
                self._tok_inv.get(m, set()).discard(n)
        for k in [k for k, v in self.situations.items() if v == n]:
            del self.situations[k]
        self.marked.discard(n)
        self.soft = {(u, v) for (u, v) in self.soft if u != n and v != n}

    def prune_old(self, tick, stale=10000, min_focus=3, w_tol=0.02):
        """删掉“很久没走过”的没用帧节点（判定同 mark_useless，只是 stale 换大），
        清理所有引用。返回删掉的个数。"""
        r = self.mark_useless(tick, stale=stale, min_focus=min_focus, w_tol=w_tol)
        n = 0
        dropped = set()
        for nd in list(r["marked"]):
            if nd in self.adj or nd in self.kind:
                self._drop_node(nd)
                dropped.add(nd)
                n += 1
        if dropped:
            # 顺序日志里指向已删帧的旧条目一并清掉（没人读，但留着是死引用）
            self.log = deque((e for e in self.log if e[1] not in dropped),
                             maxlen=self.log.maxlen)
        self.marked = set()
        return n


