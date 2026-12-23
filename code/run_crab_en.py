"""Crab - 2D window (tkinter)   [English UI]
Space pause/resume  R reset  T train/auto  +/- speed
"""
import math
import random
import threading
import time
import tkinter as tk

from framework import Net
from world import World, W, H
from crab import Crab

SIDE = 260
SPEEDS = [1, 8, None]      # 1x / 8x / Max


def _eye_target(world, c):
    """Eye target: look toward the nearest visible food (in sight); else keep heading."""
    best = None
    bd = 1e9
    for d in world.dots:
        if not d.alive or d.kind != "food":
            continue
        dx = d.x - c.x
        dy = d.y - c.y
        if dx > world.w / 2:
            dx -= world.w
        elif dx < -world.w / 2:
            dx += world.w
        if dy > world.h / 2:
            dy -= world.h
        elif dy < -world.h / 2:
            dy += world.h
        dist = math.hypot(dx, dy)
        if dist < bd:
            bd = dist
            best = (dx, dy)
    if best is None:
        return math.cos(c.heading), math.sin(c.heading)
    n = math.hypot(best[0], best[1]) or 1.0
    return best[0] / n, best[1] / n


def _draw_crab(cv, c, world=None, t=0.0):
    """Top-down crab: shell + legs (swing while moving) + claws (open/close) + turning eyes + status."""
    r = c.r
    hd = c.heading
    ch, sh = math.cos(hd), math.sin(hd)

    def P(fwd, side):
        return (c.x + ch * fwd - sh * side, c.y + sh * fwd + ch * side)

    SHELL_D, SHELL_L, SHELL_HI = "#e2582a", "#f58b55", "#ffd0ad"
    LIMB, LIMB_D = "#c8441f", "#7a2a12"

    # 走路摆动：腿随 tick 左右轻微摆（速度感）
    wig = math.sin(t * 6.0) * 0.12 if getattr(c, "_moving", True) else 0.0

    # ---- 腿：每侧 4 条，向外弯 ----
    for sg in (-1, 1):
        for k, f0 in enumerate((0.62, 0.22, -0.20, -0.58)):
            ph = wig * (1 if (k % 2 == 0) else -1) * sg
            a = P(f0 * r, sg * r * 0.74)
            b = P((f0 + 0.10 + ph) * r, sg * r * 1.32)
            d = P((f0 - 0.22 - ph) * r, sg * r * 1.78)
            cv.create_line(a[0], a[1], b[0], b[1], d[0], d[1],
                           fill=LIMB, width=3, smooth=True, capstyle="round")

    # ---- 钳臂 + 钳子 ----
    gap = 0.10 if c.clamp else 0.42
    for sg in (-1, 1):
        a = P(0.55 * r, sg * r * 0.70)
        b = P(1.05 * r, sg * r * 0.98)
        cv.create_line(a[0], a[1], b[0], b[1], fill=LIMB, width=4, capstyle="round")
        cv.create_oval(b[0] - 3.5, b[1] - 3.5, b[0] + 3.5, b[1] + 3.5, fill=LIMB, outline="")
        for g in (-1, 1):
            p_out = P(1.05 * r, sg * r * (0.98 + g * 0.16))
            p_tip = P(1.78 * r, sg * r * (0.98 + g * (0.16 + gap)))
            p_in  = P(1.05 * r, sg * r * (0.98 + g * 0.03))
            cv.create_polygon(p_out[0], p_out[1], p_tip[0], p_tip[1], p_in[0], p_in[1],
                              fill=LIMB, outline=LIMB_D, width=1)

    # ---- 甲壳 ----
    n = 40
    pts = []
    for i in range(n):
        th = 2 * math.pi * i / n
        pts.extend(P(math.cos(th) * r * 1.18, math.sin(th) * r * 0.98))
    cv.create_polygon(pts, fill=SHELL_D, outline=LIMB_D, width=2, smooth=True)
    pts2 = []
    for i in range(n):
        th = 2 * math.pi * i / n
        pts2.extend(P(math.cos(th) * r * 0.86 + r * 0.05, math.sin(th) * r * 0.64 - r * 0.10))
    cv.create_polygon(pts2, fill=SHELL_L, outline="", smooth=True)
    hl = P(r * 0.30, -r * 0.28)
    cv.create_oval(hl[0] - r * 0.30, hl[1] - r * 0.16, hl[0] + r * 0.30, hl[1] + r * 0.16,
                   fill=SHELL_HI, outline="")

    # ---- 眼睛：白底 + 黑瞳看向最近食物 + 高光 ----
    if world is not None:
        gx, gy = _eye_target(world, c)
    else:
        gx, gy = ch, sh
    # 眼柄：从头前伸出的两根短柱，末端是眼睛
    for sg in (-1, 1):
        st = P(r * 0.55, sg * r * 0.42)
        er = P(r * 0.98, sg * r * 0.52)
        cv.create_line(st[0], st[1], er[0], er[1], fill=LIMB, width=3.5, capstyle="round")
        cv.create_oval(er[0] - 5.5, er[1] - 5.5, er[0] + 5.5, er[1] + 5.5,
                       fill="#fdf6ec", outline=LIMB_D, width=1.5)
        # 瞳孔朝食物方向偏移（相对屏幕方向）
        pup = P(r * 0.98 + gx * r * 0.22, sg * r * 0.52 + gy * r * 0.22)
        cv.create_oval(pup[0] - 2.6, pup[1] - 2.6, pup[0] + 2.6, pup[1] + 2.6,
                       fill="#2a1208", outline="")
        cv.create_oval(pup[0] - 2.8, pup[1] - 2.8, pup[0] - 1.0, pup[1] - 1.0,
                       fill="#ffffff", outline="")

    # ---- 扛着的食物（在背上）----
    if c.carrying is not None:
        bob = math.sin(t * 8.0) * 2.0
        hx, hy = c.x, c.y - r * 0.55 + bob
        rr = r * 0.78
        cv.create_oval(hx - rr, hy - rr, hx + rr, hy + rr,
                       fill="#34c759", outline="#146c3a", width=2)
        cv.create_oval(hx - rr * 0.55, hy - rr * 0.60, hx - rr * 0.05, hy - rr * 0.15,
                       fill="#a8f0bb", outline="")
        cv.create_oval(hx + rr * 0.15, hy + rr * 0.15, hx + rr * 0.45, hy + rr * 0.45,
                       fill="#26a047", outline="")

    # ---- 状态动画（吃 / 毒 / 进巢）----
    if c.eat_flash > 0:
        a = c.eat_flash
        rr = r * (1.6 + (1 - a) * 1.8)
        cv.create_oval(c.x - rr, c.y - rr, c.x + rr, c.y + rr,
                       outline="#3ddc84", width=3)
        cv.create_text(c.x, c.y - rr - 10, text="+ate", fill="#1e9e57", font=("Consolas", 12, "bold"))
    if c.hit_flash > 0:
        a = c.hit_flash
        rr = r * (1.6 + (1 - a) * 1.8)
        cv.create_oval(c.x - rr, c.y - rr, c.x + rr, c.y + rr,
                       outline="#e03b2f", width=3)
        cv.create_text(c.x, c.y - rr - 10, text="Ouch!", fill="#c22a1e", font=("Consolas", 12, "bold"))
    if c.place_flash > 0:
        a = c.place_flash
        rr = r * (2.2 + (1 - a) * 2.4)
        cv.create_oval(c.x - rr, c.y - rr, c.x + rr, c.y + rr,
                       outline="#d4a017", width=4)
        cv.create_text(c.x, c.y - rr - 10, text="+1 home", fill="#b5860b", font=("Consolas", 12, "bold"))

    # ---- 饥饿指示：头顶一圈（饿时红闪，饱时绿）----
    hx2, hy2 = P(r * 0.0, -r * 1.55)
    if c.hungry():
        pulse = 0.5 + 0.5 * math.sin(t * 10.0)
        cv.create_text(hx2, hy2, text="HUNGRY", fill="#d03a2b", font=("Consolas", 11, "bold"))
        cv.create_oval(hx2 - 8, hy2 - 8, hx2 + 8, hy2 + 8, outline="#d03a2b",
                       width=1.5 + pulse)
    else:
        cv.create_text(hx2, hy2, text="full %.2f" % c.satiety, fill="#2e8b57", font=("Consolas", 10))


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Chord - Crab: Foraging & Carrying")
        self.cv = tk.Canvas(root, width=W + SIDE, height=H, bg="#f4f1e8", highlightthickness=0)
        self.cv.pack()
        bar = tk.Frame(root)
        bar.pack(fill="x")
        tk.Label(bar, anchor="w", font=("Consolas", 10),
                 text="Space pause  R reset  T train/auto  +/- speed").pack(side="left")
        self.speed_idx = 1
        self.paused = False
        self.tick = 0
        self.dt = 1 / 60
        self.acc = 0.0
        self._lock = threading.Lock()
        self._worker = None
        self._worker_on = False
        self.short_mem = True
        self.prune_total = 0
        self.last_prune_n = 0
        self.train_mode = True
        self.last = time.time()
        self._reset()
        self.train_btn = tk.Button(bar, text="Mode: Train (demo)", command=self.toggle_train)
        self.train_btn.pack(side="left", padx=8)
        tk.Button(bar, text="Show experience", command=self.show_experience).pack(side="left", padx=8)
        self.short_var = tk.BooleanVar(value=True)
        tk.Checkbutton(bar, text="Short-term memory", variable=self.short_var,
                       command=self.toggle_short_mem).pack(side="left", padx=6)
        self.short_lbl = tk.Label(bar, text="pruned 0 nodes", font=("Consolas", 9),
                                  fg="#2f6fd6", anchor="w")
        self.short_lbl.pack(side="left", padx=(0, 6))
        root.bind("<space>", lambda e: self.toggle())
        root.bind("<Key-r>", lambda e: self._reset())
        root.bind("<Key-R>", lambda e: self._reset())
        root.bind("<Key-t>", lambda e: self.toggle_train())
        root.bind("<Key-T>", lambda e: self.toggle_train())
        root.bind("<plus>", lambda e: self.bump(1))
        root.bind("<equal>", lambda e: self.bump(1))
        root.bind("<minus>", lambda e: self.bump(-1))
        root.bind("<Key-1>", lambda e: self.set_speed(0))
        root.bind("<Key-2>", lambda e: self.set_speed(1))
        root.bind("<Key-3>", lambda e: self.set_speed(2))
        self.loop()

    def _reset(self):
        self.world = World(seed=7)
        self.net = Net(hops=6, decay=0.75, beam=6)
        self.c = Crab(self.net, rng=random.Random(50))
        self.tick = 0
        self.prune_total = 0
        self.last_prune_n = 0
        import crab as _crab
        _crab.AUTO_TRAIN = bool(self.train_mode)
        _crab.SHORT_MEM = bool(getattr(self, "short_mem", True))

    def toggle(self):
        self.paused = not self.paused

    def toggle_train(self):
        self.train_mode = not self.train_mode
        import crab as _crab
        _crab.AUTO_TRAIN = bool(self.train_mode)
        self.train_btn.config(text="Mode: %s" % ("Train (demo)" if self.train_mode else "Autonomous"))

    def toggle_short_mem(self):
        self.short_mem = bool(self.short_var.get())
        import crab as _crab
        _crab.SHORT_MEM = self.short_mem

    def show_experience(self):
        """打开一个窗口：把当前网（节点+边）按“列”从左到右分层画出来（只读快照）。
        可放大/缩小、可滚动；点节点看气泡（名字/说明/邻居/连着哪些奖痛）。"""
        with self._lock:
            net = self.net
            snap_nodes = list(net.kind.keys())
            snap_kind = dict(net.kind)
            snap_label = dict(net.label)
            snap_level = dict(net.level)
            snap_edges = []
            for u in snap_nodes:
                for v in net.adj.get(u, ()):
                    if u < v:
                        snap_edges.append((u, v))
            snap_adj = {u: set(net.adj.get(u, ())) for u in snap_nodes}
            snap_w = {}
            for u in snap_nodes:
                for v in net.adj.get(u, ()):
                    if u < v:
                        snap_w[(u, v)] = (net.w.get((u, v), 1.0), net.w.get((v, u), 1.0))
            snap_src = {}
            for n, kd in snap_kind.items():
                if kd in ("reward", "pain"):
                    snap_src[n] = set(net.adj.get(n, ()))

        cat_of = {"smell": "prim", "drive": "prim", "threat": "prim",
                  "situation": "situ", "group": "situ", "motor": "motor",
                  "reward": "misc", "pain": "misc"}
        col = {"motor": "#2f6fd6", "situation": "#d98c1f", "group": "#b58a3a",
               "reward": "#e8b400", "pain": "#c0392b", "smell": "#7aa6c2",
               "drive": "#8e6cc0", "threat": "#b06a6a"}
        rad = {"motor": 11, "situation": 7, "group": 8, "reward": 11, "pain": 11,
               "smell": 3, "drive": 6, "threat": 5}
        win = tk.Toplevel(self.root)
        win.title("Experience (nodes + edges)  N=%d  E=%d  reward/pain links=%d" % (
            len(snap_nodes), len(snap_edges), len(snap_src)))
        top = tk.Frame(win)
        top.pack(fill="x")

        SUB_ORDER = [("cv_pool", "Global pooled cv0..3"), ("cv_dir", "Horizontal 5 segs cv00..43"),
                     ("cv_v", "Vertical 2 bands cvV00..13"), ("olf", "Smell total [气0..1]"),
                     ("olf_dir", "Smell dir [气0L..1R]"), ("touch", "Touch [触0..2]"),
                     ("motion", "Motion [变0..3 / 动]"),
                     ("state", "Body state [钳合/夹物/饥饿]")]

        def subkind(n):
            lab = snap_label.get(n, "")
            if lab.startswith("cvV"):
                return "cv_v"
            if lab.startswith("cv"):
                return "cv_dir" if len(lab) >= 4 else "cv_pool"
            if lab.startswith("气"):
                return "olf_dir" if len(lab) >= 3 else "olf"
            if lab.startswith("触"):
                return "touch"
            if lab.startswith("变") or lab == "动":
                return "motion"
            if lab.startswith(("钳合", "夹物", "饥饿")):
                return "state"
            return "state"

        body = tk.Frame(win)
        body.pack(fill="both", expand=True)
        cv = tk.Canvas(body, width=1000, height=700, bg="#fbf9f2", highlightthickness=0)
        sb_v = tk.Scrollbar(body, orient="vertical", command=cv.yview)
        sb_h = tk.Scrollbar(body, orient="horizontal", command=cv.xview)
        cv.configure(yscrollcommand=sb_v.set, xscrollcommand=sb_h.set)
        sb_v.pack(side="right", fill="y")
        sb_h.pack(side="bottom", fill="x")
        cv.pack(side="left", fill="both", expand=True)

        chk = {}
        for name, key, default in (("Innate", "prim", True),
                                   ("Frame", "situ", True),
                                   ("Motor", "motor", True),
                                   ("Reward/Pain", "misc", True)):
            v = tk.BooleanVar(value=default)
            chk[key] = v
            tk.Checkbutton(top, text=name, variable=v, command=lambda: redraw()).pack(side="left", padx=4)
        state = {"pos": {}, "zoom": 1.0}

        def zoom_btn(d):
            state["zoom"] = max(0.4, min(2.5, state["zoom"] + d))
            redraw()

        tk.Button(top, text="Zoom +", command=lambda: zoom_btn(0.25)).pack(side="left", padx=6)
        tk.Button(top, text="Zoom -", command=lambda: zoom_btn(-0.25)).pack(side="left")
        tk.Button(top, text="100%", command=lambda: (state.__setitem__("zoom", 1.0), redraw())).pack(side="left", padx=6)
        state["zlab"] = tk.Label(top, text="×1.00", font=("Consolas", 9))
        state["zlab"].pack(side="left")

        def _tw(t):
            return sum(12.0 if ord(c) > 127 else 7.0 for c in t)

        def layout(vis, show_prim):
            """分层摆放：从上到下每一层一条横带（输入→情景→中层→高层→动作→奖惩），
            同层一律单行横向排开（放不下就加宽画布、用横向滚动条），层名放左侧。"""
            z = state["zoom"]
            pos = {}
            labels = []
            STEP_X, STEP_Y = 27.0, 30.0
            BAND_GAP = 24.0
            W = 1180.0
            x0 = 172.0
            y = 62.0

            # 每个带：(层标题, [(小标题, [节点...]), ...])
            bands = []
            if show_prim:
                prim = [n for n in vis if cat_of.get(snap_kind.get(n, "smell")) == "prim"]
                groups = []
                for o, t in SUB_ORDER:
                    ns = sorted([n for n in prim if (subkind(n) or "state") == o],
                                key=lambda n: snap_label.get(n, ""))
                    if ns:
                        groups.append(("· " + t, ns))
                if groups:
                    bands.append(("Innate nodes (input)", groups))
            grp = sorted([n for n in vis if snap_kind.get(n) == "group"],
                         key=lambda n: snap_label.get(n, ""))
            if grp:
                bands.append(("Source groups (split first)", [("", grp)]))
            by_lv = {}
            for n in vis:
                if cat_of.get(snap_kind.get(n, "smell")) == "situ" and snap_kind.get(n) != "group":
                    by_lv.setdefault(snap_level.get(n, 0), []).append(n)
            for lv in sorted(by_lv):
                ns = sorted(by_lv[lv], key=lambda n: snap_label.get(n, ""))
                if lv == 0:
                    ttl = "Layer0 scene"
                elif lv == 1:
                    ttl = "Layer1 mid K1"
                elif lv == 2:
                    ttl = "Layer2 high K2"
                else:
                    ttl = "Layer%d" % lv
                bands.append((ttl, [("", ns)]))
            for key, title in (("motor", "Motor nodes (output)"), ("misc", "Reward/Pain")):
                ns = [n for n in vis if cat_of.get(snap_kind.get(n, "smell")) == key]
                if ns:
                    bands.append((title, [("", ns)]))

            def _ncap(gs):
                return sum(len(ns) for _c, ns in gs)

            max_w = W
            for ttl, gs in bands:
                cells = []
                for cap, ns in gs:
                    if cap:
                        cells.append(("cap", cap, _tw(cap) + 14.0))
                    for nd in ns:
                        cells.append(("nd", nd, STEP_X))
                if not cells:
                    continue
                # 单行：一层只占一行，宽度按节点数累加
                bh = STEP_Y + 10.0
                labels.append((x0 * 0.5, y + bh / 2.0 - 7.0,
                               "%s  (%d)" % (ttl, _ncap(gs))))
                cy = y + STEP_Y * 0.5
                cx = x0
                for kd_, pay, w_ in cells:
                    if kd_ == "cap":
                        labels.append((cx + w_ * 0.5, cy - 7.0, pay))
                    else:
                        pos[pay] = (cx + STEP_X * 0.5, cy)
                    cx += w_
                max_w = max(max_w, cx + 16.0)
                y += bh + BAND_GAP
            bottom = max(y, 320.0)
            used_w = max(max_w, W)
            if z != 1.0:
                for n, (px, py) in list(pos.items()):
                    pos[n] = (px * z, py * z)
                labels = [(lx * z, ly * z, t) for lx, ly, t in labels]
                used_w *= z
                bottom *= z
            return pos, labels, used_w, bottom

        def redraw():
            cv.delete("all")
            z = state["zoom"]
            state["zlab"].config(text="×%.2f" % z)
            show_prim = chk["prim"].get()
            vis = [n for n in snap_nodes if chk[cat_of.get(snap_kind.get(n, "smell"), "prim")].get()]
            if show_prim:
                vis = [n for n in vis
                       if not (cat_of.get(snap_kind.get(n, "smell")) == "prim" and not snap_adj.get(n))]
            vset = set(vis)
            pos, labels, wmax, hmax = layout(vis, show_prim)
            state["pos"] = pos
            cv.create_text(12, 6, anchor="nw", font=("Consolas", 9), fill="#555",
                           text="Layered top to bottom: innate (input) -> source groups -> layer0 scene -> layer1 mid K1 -> layer2 high K2 -> motors -> reward/pain   |   click a node for name & neighbours")
            for x, y, t in labels:
                c2 = "#a3aebb" if t.startswith("· ") else "#6c7a86"
                cv.create_text(x, y, anchor="n", font=("Consolas", 8, "bold" if not t.startswith("· ") else "normal"),
                               fill=c2, text=t)
            sel = state.get("sel")
            if sel is not None and sel not in vset:
                sel = None
            hi_nb = set()
            hi_edges = []
            if sel is not None:
                for u, v in snap_edges:
                    if u in vset and v in vset and (u == sel or v == sel):
                        hi_edges.append((u, v))
                        hi_nb.add(v if u == sel else u)
            hi_set = ({sel} | hi_nb) if sel is not None else set()
            for u, v in snap_edges:
                if u not in vset or v not in vset:
                    continue
                x1, y1 = pos[u]
                x2, y2 = pos[v]
                if (u, v) not in hi_edges:
                    wab, wba = snap_w.get((u, v), (1.0, 1.0))
                    wv = wab if abs(wab - 1.0) >= abs(wba - 1.0) else wba
                    if abs(wv - 1.0) > 1e-6:
                        c_ = "#e08a7a" if wv > 1.0 else "#7fb08a"
                        wd_ = 1 + min(3.0, abs(wv - 1.0) * 1.5)
                    else:
                        c_ = "#ded8ca"
                        wd_ = 1
                    if sel is not None and (u not in hi_set or v not in hi_set):
                        c_ = "#eeeae0"
                    cv.create_line(x1, y1, x2, y2, fill=c_, width=wd_)
            for u, v in hi_edges:
                if u not in vset or v not in vset:
                    continue
                x1, y1 = pos[u]
                x2, y2 = pos[v]
                cv.create_line(x1, y1, x2, y2, fill="#b03a00", width=2)
            for n in vis:
                kd = snap_kind.get(n, "smell")
                r = max(2.0, rad.get(kd, 4) * min(1.5, z))
                if kd in ("motor", "reward", "pain"):
                    r = max(r, 13.0)
                x, y = pos[n]
                dim = (sel is not None and n not in hi_set)
                fill = col.get(kd, "#888")
                if dim:
                    fill = "#d9d5cc"
                if n == sel:
                    r = r + 3.0
                cv.create_oval(x - r, y - r, x + r, y + r, fill=fill,
                               outline=("#b03a00" if n == sel else ("#333" if not dim else "#bdb8ad")),
                               width=(3 if n == sel else 1))
                lbl = snap_label.get(n, "?")
                if kd in ("motor", "reward", "pain") and not dim:
                    cv.create_text(x, y, text=lbl, font=("Consolas", 7, "bold"), fill="#ffffff")
                if n == sel and kd not in ("motor", "reward", "pain"):
                    cv.create_text(x, y, text=lbl, font=("Consolas", 7, "bold"), fill="#3a2a20")
            cv.configure(scrollregion=(0, 0, max(wmax, 1000), max(hmax, 300)))
            cv.create_text(12, 22, anchor="nw", font=("Consolas", 8), fill="#999",
                           text="(click a node: a bubble near the mouse shows its type, content, neighbours)")
            _destroy_tip()

        def _destroy_tip():
            w = state.get("tip")
            if w is not None:
                try:
                    w.destroy()
                except Exception:
                    pass
                state["tip"] = None

        def _hide_tip(clear_sel=True):
            if clear_sel and state.get("sel") is not None:
                state["sel"] = None
                redraw()
            _destroy_tip()

        def _show_tip(text, rx, ry):
            _destroy_tip()
            tip = tk.Toplevel(win)
            tip.overrideredirect(True)
            tip.attributes("-topmost", True)
            try:
                tip.attributes("-alpha", 0.82)
            except Exception:
                pass
            lbl = tk.Label(tip, text=text, justify="left", font=("Consolas", 9),
                           bg="#2b2b2b", fg="#f2f2f2", padx=8, pady=5,
                           relief="solid", borderwidth=1)
            lbl.pack()
            tip.update_idletasks()
            w, h = tip.winfo_reqwidth(), tip.winfo_reqheight()
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            x = rx + 14 if rx + 14 + w < sw else rx - w - 14
            y = ry + 14 if ry + 14 + h < sh else ry - h - 14
            tip.geometry("+%d+%d" % (x, y))
            tip.bind("<Button-1>", lambda e: _hide_tip())
            win.bind("<Escape>", lambda e: _hide_tip())
            state["tip"] = tip

        def _innate_desc(label):
            if label.startswith("cvV"):
                band = "upper band (higher / farther)" if label[3] == "0" else "lower band (lower / nearer)"
                c = int(label[4:])
                return "vertical innate node: channel %d sum in the %s of the view (elevation)" % (c, band)
            if label.startswith("cv") and len(label) == 4 and label[2].isdigit():
                seg = "left segment" if label[2] == "0" else ("right segment" if label[2] == "4" else "segment %d" % (int(label[2]) + 1))
                c = int(label[3])
                return "horizontal innate node: channel %d sum in the %s of the view (5 equal segments)" % (c, seg)
            if label.startswith("cv") and len(label) == 3 and label[2].isdigit():
                c = int(label[2])
                return "global pooled innate node: max of channel %d over the whole view (present or not)" % c
            if label.startswith("气") and len(label) == 3 and label[2] in "LMR":
                ch = int(label[1])
                d = {"L": "on the left", "M": "straight ahead", "R": "on the right"}[label[2]]
                return "smell-direction innate node: channel %d smell is %s (up to 5 bins)" % (ch, d)
            if label.startswith("气") and label[1:].isdigit():
                k = int(label[1])
                return "smell-intensity innate node: total strength of channel %d (0=nest / 1=poison)" % k
            if label.startswith("触"):
                k = int(label[1])
                return "touch innate node: something is touching the %s side" % (["front", "left", "right"][k] if k < 3 else str(k))
            if label.startswith("变") and len(label) == 2:
                c = int(label[1])
                return "motion innate node: frame-to-frame conv diff on channel %d (is this feature changing)" % c
            if label == "动":
                return "motion innate node: some conv feature changed clearly between two frames (moving)"
            if label in ("钳合", "夹物", "饥饿"):
                return {"钳合": "body state: claws currently closed",
                        "夹物": "body state: currently carrying food",
                        "饥饿": "body state: satiety is below the hunger threshold"}[label]
            return None

        def _click(e):
            pos = state["pos"]
            ex, ey = cv.canvasx(e.x), cv.canvasy(e.y)
            best, bd = None, 1e9
            for n, p in pos.items():
                dd = (p[0] - ex) ** 2 + (p[1] - ey) ** 2
                if dd < bd:
                    bd, best = dd, n
            tol = 20.0 / max(0.3, state.get("zoom", 1.0))
            if not (best is not None and bd <= tol * tol):
                _hide_tip()
                return
            state["sel"] = best
            redraw()
            RANK = {"smell": 0, "drive": 0, "threat": 0, "reward": 0, "pain": 0,
                    "group": 1, "situation": 2, "motor": 3}
            r_me = RANK.get(snap_kind.get(best, ""), 1)
            nb_up, nb_mid, nb_dn = [], [], []
            for u, v in snap_edges:
                if u == best:
                    nbk = snap_kind.get(v, "")
                    nbl = snap_label.get(v, "?")
                elif v == best:
                    nbk = snap_kind.get(u, "")
                    nbl = snap_label.get(u, "?")
                else:
                    continue
                rr = RANK.get(nbk, 1)
                if rr < r_me:
                    nb_up.append(nbl)
                elif rr > r_me:
                    nb_dn.append(nbl)
                else:
                    nb_mid.append(nbl)
            lines = ["node %d  [%s]" % (best, snap_kind.get(best, "?")),
                     "name: " + snap_label.get(best, "?")]
            _desc = _innate_desc(snap_label.get(best, ""))
            if snap_kind.get(best) == "group":
                _src = snap_label.get(best, "group-?")[2:]
                _desc = ("Source group node: inputs of the same source (%s) are packed into this group node first, then the group connects to frames; "
                         "a group shared by several frames is built once" % _src)
            if _desc:
                lines.append("desc: " + _desc)
            lv = snap_level.get(best)
            if lv is not None:
                lines.append("level: %s" % lv)

            def _add(title, arr):
                if not arr:
                    return
                lines.append("%s (%d):" % (title, len(arr)))
                for i in range(0, min(len(arr), 6), 3):
                    lines.append("  " + "  ".join(arr[i:i + 3]))
                if len(arr) > 6:
                    lines.append("  …")
            _add("▲ Upstream (input side)", nb_up)
            _add("◆ Same layer", nb_mid)
            _add("▼ Downstream (output side)", nb_dn)
            if snap_src:
                nbs = snap_src.get(best)
                if nbs:
                    kind_nm = {"reward": "reward (boost)", "pain": "pain (suppress)"}.get(snap_kind.get(best), "?")
                    tags = [snap_label.get(tgt, "?") for tgt in sorted(nbs)
                            if snap_kind.get(tgt) not in ("reward", "pain")]
                    if tags:
                        lines.append("reward/pain node [%s] connects %d nodes:" % (kind_nm, len(tags)))
                        for i in range(0, min(len(tags), 8), 4):
                            lines.append("  " + "  ".join(tags[i:i + 4]))
                        if len(tags) > 8:
                            lines.append("  …")
            _show_tip("\n".join(lines), e.x_root, e.y_root)

        def _wheel(e):
            _destroy_tip()
            cv.yview_scroll(int(-e.delta / 120), "units")

        def _swheel(e):
            _destroy_tip()
            cv.xview_scroll(int(-e.delta / 120), "units")

        cv.bind("<MouseWheel>", _wheel)
        cv.bind("<Shift-MouseWheel>", _swheel)
        cv.bind("<Button-1>", _click)

        def _on_resize(e):
            if state.get("_resizing"):
                return
            state["_resizing"] = True
            win.after(80, _do_resize)

        def _do_resize():
            state["_resizing"] = False
            redraw()

        cv.bind("<Configure>", _on_resize)
        redraw()

    def set_speed(self, i):
        self.speed_idx = max(0, min(len(SPEEDS) - 1, i))

    def bump(self, d):
        self.set_speed(self.speed_idx + d)

    def _step_once(self):
        w = self.net
        # 饱食度变化：吃到才涨（在 outcome 里），饥饿标记由感知自动带出
        self.world.step(self.dt)
        act, ate, hit, placed = self.c.tick(self.world, self.world.critter, self.tick, self.dt)
        import crab as _crab
        _pe = max(1, int(_crab.PRUNE_EVERY))
        if self.short_mem and self.tick and self.tick % _pe == 0:
            _n = self.c.last_prune_n
            self.last_prune_n = _n
            self.prune_total += _n
        self.tick += 1

    def _max_worker(self):
        while self._worker_on:
            for _ in range(20):
                if not self._worker_on:
                    return
                with self._lock:
                    self._step_once()
            time.sleep(0)

    def _sync_worker(self):
        want = (SPEEDS[self.speed_idx] is None) and (not self.paused)
        if want and not self._worker_on:
            self._worker_on = True
            self._worker = threading.Thread(target=self._max_worker, daemon=True)
            self._worker.start()
        elif not want and self._worker_on:
            self._worker_on = False
            self._worker = None

    def draw(self):
        cv = self.cv
        cv.delete("all")
        w = self.world
        # 场地
        cv.create_rectangle(0, 0, w.w, w.h, outline="#b9b2a0", width=2)
        # 巢（长方形，可见色块；也是感知里的可见色）
        nx, ny = w.nest_xy
        cv.create_rectangle(nx - w.nest_w / 2, ny - w.nest_h / 2,
                            nx + w.nest_w / 2, ny + w.nest_h / 2,
                            fill="#b89c4d", outline="#8a7434", width=3)
        cv.create_text(nx, ny - w.nest_h / 2 + 12, text="NEST", fill="#5a4b1e", font=("Consolas", 11, "bold"))
        # 物体（巢的 dots 单独画成矩形，跳过）
        for d in w.dots:
            if not d.alive or d.kind == "nest":
                continue
            col = "#%02x%02x%02x" % tuple(int(max(0, min(1, x)) * 255) for x in d.rgb)
            cv.create_oval(d.x - d.r, d.y - d.r, d.x + d.r, d.y + d.r, fill=col, outline="#4a4a4a")
        # 螃蟹（扛着食物时画在背上，不再单独画食物球）
        c = w.critter
        _draw_crab(cv, c, w, self.tick * 0.02)
        # 右栏信息
        x0 = w.w + 10
        lines = [
            "tick %d" % self.tick,
            "state %s" % ("paused" if self.paused else "running"),
            "speed %s" % ("Max" if SPEEDS[self.speed_idx] is None else "x%d" % SPEEDS[self.speed_idx]),
            "mode %s" % ("train (demo)" if self.train_mode else "autonomous"),
            "satiety %.2f %s" % (c.satiety, "hungry" if c.hungry() else "full"),
            "claw %s  carrying %s" % ("closed" if c.clamp else "open", "yes" if c.carrying else "no"),
            "ate %d  nested %d  poison %d" % (w.eaten, w.placed, w.hits),
            "frames %d  edges %d" % (sum(1 for k in self.net.kind.values() if k == "situation"), self.net.edges),
        ]
        for i, t in enumerate(lines):
            cv.create_text(x0, 18 + i * 22, text=t, anchor="w", fill="#3a352a", font=("Consolas", 11))
        cv.create_text(x0, 18 + len(lines) * 22 + 6,
                       text="short-term memory: %d ticks, pruned %d" % (int(__import__("crab").PRUNE_EVERY), self.last_prune_n),
                       anchor="w", fill="#2f6fd6", font=("Consolas", 10))
        # 3D 视野：16 列 × 9 行的 RGB 网格（球在格子里是圆形色斑）
        cv.create_rectangle(x0 - 4, 214, x0 + 234, 344, fill="#111111", outline="#555", width=1)
        grid = getattr(w, "_last_px", None)
        if grid is None or len(grid) != 9 or len(grid[0]) != 16:
            grid, _ = w.raster(w.critter.heading)
        cw = 230.0 / 16.0
        chh = 126.0 / 9.0
        for j in range(9):
            for i in range(16):
                rr, gg, bb = grid[j][i]
                col = "#%02x%02x%02x" % (int(max(0, min(1, rr)) * 255),
                                         int(max(0, min(1, gg)) * 255),
                                         int(max(0, min(1, bb)) * 255))
                xA = x0 + i * cw
                yA = 217 + j * chh
                cv.create_rectangle(xA, yA, xA + cw, yA + chh, fill=col, outline="")
        cv.create_text(x0 - 2, 348, text="3D view 16 cols (left->right) x 9 rows (top->bottom)",
                       anchor="w", fill="#3a352a", font=("Consolas", 9))
        self.short_lbl.config(text="pruned %d nodes" % self.prune_total)

    def loop(self):
        now = time.time()
        real = min(0.05, now - self.last)
        self.last = now
        self._sync_worker()
        if SPEEDS[self.speed_idx] is not None and not self.paused:
            with self._lock:
                self.acc += real * SPEEDS[self.speed_idx]
                steps = 0
                while self.acc >= self.dt and steps < 40:
                    self._step_once()
                    self.acc -= self.dt
                    steps += 1
        if self._worker_on:
            if now - getattr(self, "_last_draw", 0.0) >= 0.08:
                self._last_draw = now
                with self._lock:
                    self.draw()
            self.root.after(30, self.loop)
            return
        self.draw()
        self.root.after(16, self.loop)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
