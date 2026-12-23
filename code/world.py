"""和弦 · 螃蟹世界（简化 2D）

任务：带饥饿系统的贻贝搬运。
  - 饱食度 satiety ∈ [0,1]，随时间下降；低于 HUNGER_TH 视为“饥饿”，否则“饱食”。
  - 饥饿（satiety < HUNGER_TH）：靠近绿色食物 → 直接吃（satiety + EAT_GAIN，即时奖 +1）。
  - 饱食（satiety >= HUNGER_TH）：食物不能直接吃，须钳子闭合（G）靠近夹住 → 搬回巢穴 →
    进巢自动放下（延迟奖 +1）。中途松开钳子食物掉在身前。
  - 毒刺（红/青/蓝）：碰到 −1（同磷虾毒）。
  - 巢穴：中心圆域半径 110，带巢味；进巢放下搬运的食物才算奖。
  - 视觉：正前方 ±60° 共 100 格像素（距离衰减 + 画家算法遮挡）
  - 嗅觉：2 通道（巢味 / 毒味），有方向（3 或 5 档）；食物只靠视觉（与眼睛重复的食味已删）
  - 触觉：正前 / 左 / 右 近身碰触
"""

import math
import random

W, H = 900.0, 640.0
HALF_FOV = 1.05           # ±60°
VCOLS, VROWS = 16, 9      # 3D 视野：水平 16 列（方位角）× 垂直 9 行（俯角）
VHALF = 0.65              # 垂直半视角（弧度，约 ±37°）
CAM_H = 40.0              # 相机离地高度
CAM_DOWN = 0.18           # 相机固定下倾角（弧度，约 10°）：地平线略高于画面上缘，画面以地面为主
SIGHT_RANGE = 360.0

NEST_W, NEST_H = 220.0, 140.0   # 巢穴（长方形）宽、高
NEST_R = NEST_W * 0.5           # 兼容旧字段（半径口径）
NEST_X, NEST_Y = W * 0.5, H * 0.5

HUNGER_TH = 0.35          # 饱食度低于它 = 饥饿
SATIETY_DECAY = 1.0 / 120.0  # 每秒下降（约 120 秒从满到空；别饿太快）
EAT_GAIN = 0.22           # 吃一份食物回多少饱食度


def torus_delta(ax, ay, bx, by, w, h):
    dx, dy = bx - ax, by - ay
    if dx > w / 2:
        dx -= w
    elif dx < -w / 2:
        dx += w
    if dy > h / 2:
        dy -= h
    elif dy < -h / 2:
        dy += h
    return dx, dy


def wrap(x, y, w, h):
    return x % w, y % h


class Dot:
    __slots__ = ("x", "y", "rgb", "r", "alive", "kind")

    def __init__(self, x, y, rgb, r=10.0, kind="food"):
        self.x, self.y, self.rgb, self.r, self.alive, self.kind = x, y, rgb, r, True, kind


class Critter:
    """螃蟹身体（物理上是一个圆盘；造型只是画出来的）。"""
    def __init__(self, x, y, heading=0.0):
        self.x, self.y = x, y
        self.heading = heading
        self.speed = 46.0
        self.turn_speed = 2.6
        self.r = 10.0
        self.clamp = False          # 钳子是否闭合
        self.carrying = None        # 夹着的食物 Dot（None=空手）
        self.satiety = 0.55         # 饱食度
        self.eat_flash = 0.0
        self.hit_flash = 0.0
        self.place_flash = 0.0

    def hungry(self):
        return self.satiety < HUNGER_TH


class World:
    def __init__(self, seed=7, w=W, h=H, n_food=14, n_harm=3):
        self.rng = random.Random(seed)
        self.w, self.h = w, h
        self.t = 0.0
        self.edible_rgb = (0.15, 0.85, 0.25)     # 绿——食物
        self.harmful_rgb = (0.90, 0.15, 0.15)
        self.cyan_rgb = (0.10, 0.80, 0.85)
        self.blue_rgb = (0.15, 0.25, 0.90)
        self.nest_xy = (w * 0.5, h * 0.5)
        self.nest_r = NEST_R
        self.nest_w, self.nest_h = NEST_W, NEST_H
        self.nest_rgb = (0.72, 0.62, 0.30)      # 巢穴的可见颜色（土黄）
        self.dots = []
        self.critter = Critter(w * 0.5, h * 0.5 + 40.0, heading=self.rng.uniform(0, 6.28))
        self._push_out_of_nest(self.critter)
        self._spawn_food(n_food)
        self._spawn_harm(n_harm)
        self.eaten = 0
        self.placed = 0            # 搬进巢的食物数
        self.hits = 0
        self._eat_cd = 0.0
        self._hit_cd = 0.0

    def in_nest(self, x, y):
        """点 (x,y) 是否在长方形巢穴内（考虑环形边界）。"""
        dx, dy = torus_delta(self.nest_xy[0], self.nest_xy[1], x, y, self.w, self.h)
        return abs(dx) <= self.nest_w * 0.5 and abs(dy) <= self.nest_h * 0.5

    def _push_out_of_nest(self, c):
        dx, dy = torus_delta(self.nest_xy[0], self.nest_xy[1], c.x, c.y, self.w, self.h)
        if self.in_nest(c.x, c.y):
            # 往最近的短边外推
            if abs(dx) / (self.nest_w * 0.5) >= abs(dy) / (self.nest_h * 0.5):
                sx = 1.0 if dx >= 0 else -1.0
                c.x = (self.nest_xy[0] + sx * (self.nest_w * 0.5 + 70)) % self.w
            else:
                sy = 1.0 if dy >= 0 else -1.0
                c.y = (self.nest_xy[1] + sy * (self.nest_h * 0.5 + 70)) % self.h
            if c.carrying is not None:
                c.carrying.x, c.carrying.y = c.x, c.y

    def _spawn_food(self, n):
        for _ in range(n):
            x, y = self.rng.uniform(30, self.w - 30), self.rng.uniform(30, self.h - 30)
            self.dots.append(Dot(x, y, self.edible_rgb, kind="food"))

    def _spawn_harm(self, n):
        for _ in range(n):
            col = self.rng.choice((self.harmful_rgb, self.cyan_rgb, self.blue_rgb))
            self.dots.append(Dot(self.rng.uniform(30, self.w - 30), self.rng.uniform(30, self.h - 30),
                                 col, kind="harm"))

    # ---------- 感知（固定层）----------
    def raster(self, heading=None):
        """3D 透视视野：25 列（水平方位角）× 4 行（垂直俯角）。针孔相机模型：
          - 相机在蟹头位置、离地 CAM_H，水平向前看；
          - 水平列坐标 u = (方位角 + HALF_FOV) / col_step；
          - 垂直：向下的俯角 elev = atan2(CAM_H - 物体中心高度, 距离)，
            行坐标 vr = (VHALF + elev) / row_step —— 地平线在行 1.5，
            **越近的物体越靠下（行号越大），越远越靠近地平线**；
          - 张角半径 half = atan2(r, dist)，列/行各按自己的角步长换算 → 真 3D 透视（近大远小、近低远高）。
        返回 (grid[VROWS][VCOLS][3], op[VROWS][VCOLS])。"""
        c = self.critter
        hd = c.heading if heading is None else heading
        grid = [[[0.0, 0.0, 0.0] for _ in range(VCOLS)] for _ in range(VROWS)]
        op = [[0.0] * VCOLS for _ in range(VROWS)]
        col_step = 2.0 * HALF_FOV / (VCOLS - 1)
        row_step = 2.0 * VHALF / (VROWS - 1)

        covers = []
        for d in self.dots:
            if not d.alive:
                continue
            dx, dy = torus_delta(c.x, c.y, d.x, d.y, self.w, self.h)
            dist = math.hypot(dx, dy)
            if dist > SIGHT_RANGE or dist < 1e-6:
                continue
            ang = (math.atan2(dy, dx) - hd + math.pi) % (2 * math.pi) - math.pi
            if abs(ang) > HALF_FOV:
                continue
            u = (ang + HALF_FOV) / col_step
            # 亮度衰减放缓（距离只做衰减/明暗，不让远处直接“看不见”）
            fall = max(0.28, math.exp(-dist / (SIGHT_RANGE * 0.95)))
            wgt = d.r / (d.r + dist * 0.08)
            base = min(1.0, fall * wgt)
            # 物体中心离地高度：球体 = 半径（落在地面上），巢=贴地（0）
            center_h = 0.0 if d.kind == "nest" else min(d.r, 30.0)
            elev = math.atan2(max(CAM_H - center_h, 1.0), dist)
            # 行坐标：垂直屏幕覆盖 [CAM_DOWN-VHALF, CAM_DOWN+VHALF] 的俯角范围
            # 远处（elev→0）落在画面上方（行号小），近处（elev 大）落在画面下方（行号大）
            vr = (elev + VHALF - CAM_DOWN) / row_step
            half = math.atan2(d.r, max(dist, 1e-6))
            rc = max(0.55, half / col_step)
            rr = max(0.55, half / row_step)
            if vr < -rr or vr > VROWS - 1 + rr:
                continue
            j0 = max(0, int(math.floor(vr - rr)))
            j1 = min(VROWS - 1, int(math.ceil(vr + rr)))
            i0 = max(0, int(math.floor(u - rc)))
            i1 = min(VCOLS - 1, int(math.ceil(u + rc)))
            hit = False
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    # 格心坐标 (i+0.5, j+0.5) 与球心比较
                    fx = ((i + 0.5) - u) / rc
                    fy = ((j + 0.5) - vr) / rr
                    q = fx * fx + fy * fy
                    if q > 1.0:
                        continue
                    shade = 0.55 + 0.45 * (1.0 - q)
                    covers.append((dist, j, i, d.rgb, base * shade))
                    hit = True
            if not hit:
                # 球很小/落在格间：点亮最近的像素格（不至于“消失”）
                ii = min(VCOLS - 1, max(0, int(round(u))))
                jj = min(VROWS - 1, max(0, int(round(vr))))
                covers.append((dist, jj, ii, d.rgb, base))
        # ---- 巢穴：地面矩形，按逐像素射线求交投影（真实比例，近大远小）----
        for j in range(VROWS):
            elev = (j + 0.5) * row_step - VHALF + CAM_DOWN
            if elev <= 0.02:
                continue                      # 地平线以上，看不到地面
            gd = CAM_H / math.tan(elev)
            if gd > SIGHT_RANGE:
                continue
            for i in range(VCOLS):
                ang = (i + 0.5) * col_step - HALF_FOV
                wx = c.x + gd * math.cos(hd + ang)
                wy = c.y + gd * math.sin(hd + ang)
                if not self.in_nest(wx, wy):
                    continue
                # 距离衰减+棋盘细纹（让底面有质感）
                shade = max(0.42, math.exp(-gd / (SIGHT_RANGE * 0.9)))
                tx = int(wx // 22) + int(wy // 22)
                tex = 0.88 if (tx & 1) else 1.0
                covers.append((gd, j, i, self.nest_rgb, min(1.0, 0.85 * shade * tex)))
        covers.sort(key=lambda t: -t[0])
        for dist, j, i, rgb, a in covers:
            a = max(0.0, min(1.0, a))
            pa = grid[j][i]
            pa[0] = rgb[0] * a
            pa[1] = rgb[1] * a
            pa[2] = rgb[2] * a
            op[j][i] = a
        return grid, op

    def _smell_parts(self):
        """每条化学源的贡献：(通道, 相对方位角, 强度)。
        0 = 巢味（离巢越近越浓，巢内最浓）
        1 = 毒味（所有毒刺贡献之和）
        （食物味已删：食物只靠视觉，气味不再重复提供食物信息）"""
        c = self.critter
        parts = []
        dx, dy = torus_delta(c.x, c.y, self.nest_xy[0], self.nest_xy[1], self.w, self.h)
        ox = max(abs(dx) - self.nest_w * 0.5, 0.0)
        oy = max(abs(dy) - self.nest_h * 0.5, 0.0)
        dn = math.hypot(ox, oy)
        v0 = min(1.5, math.exp(-dn / 520.0) * 0.95 + (0.25 if dn <= 0.0 else 0.0))
        if v0 > 0.0:
            parts.append((0, math.atan2(dy, dx) - c.heading, v0))
        for d in self.dots:
            if not d.alive:
                continue
            if d.kind == "harm":
                dx, dy = torus_delta(c.x, c.y, d.x, d.y, self.w, self.h)
                dist = math.hypot(dx, dy)
                s = math.exp(-dist / 360.0) * 0.45
                if s > 0.0:
                    parts.append((1, math.atan2(dy, dx) - c.heading, s))
        return parts

    def smell(self):
        """2 条化学通道总强度（无方向）：巢味 / 毒味。"""
        out = [0.0, 0.0]
        for ch, _ang, v in self._smell_parts():
            out[ch] += v
        return [min(1.5, x) for x in out]

    def smell_dirs(self, nbins=3):
        """有方向的嗅觉：每条通道按相对方位分 nbins 份（默认 3 = 左/前/右；
        5 = 左后/左前/正前/右前/右后，且正前档收窄到 ±0.30 rad，便于“闻着味直走”）。"""
        out = [[0.0] * nbins for _ in range(2)]
        for ch, ang, v in self._smell_parts():
            ang = (ang + math.pi) % (2 * math.pi) - math.pi
            if nbins == 3:
                if abs(ang) <= 0.6:
                    out[ch][1] += v
                elif ang > 0:
                    out[ch][2] += v
                else:
                    out[ch][0] += v
            else:
                if abs(ang) <= 0.30:
                    k = 2
                elif ang > 0:
                    k = 3 if ang <= 1.05 else 4
                else:
                    k = 1 if ang >= -1.05 else 0
                out[ch][k] += v
        return [[min(1.5, x) for x in row] for row in out]

    def touches(self):
        """触觉 3 路：正前 / 左 / 右 近身是否碰到东西（返回 3 个 0/1）。"""
        c = self.critter
        out = [0, 0, 0]
        for d in self.dots:
            if not d.alive:
                continue
            dx, dy = torus_delta(c.x, c.y, d.x, d.y, self.w, self.h)
            dist = math.hypot(dx, dy)
            if dist > c.r + d.r + 8.0:
                continue
            ang = (math.atan2(dy, dx) - c.heading + math.pi) % (2 * math.pi) - math.pi
            if abs(ang) <= 0.55:
                out[0] = 1
            elif 0.55 < ang <= HALF_FOV:
                out[1] = 1
            elif -HALF_FOV <= ang < -0.55:
                out[2] = 1
        return out

    # ---------- 行动 ----------
    def step(self, dt):
        self.t += dt
        c = self.critter
        c.satiety = max(0.0, c.satiety - SATIETY_DECAY * dt)
        if c.eat_flash > 0:
            c.eat_flash = max(0.0, c.eat_flash - dt * 2.5)
        if c.hit_flash > 0:
            c.hit_flash = max(0.0, c.hit_flash - dt * 2.5)
        if c.place_flash > 0:
            c.place_flash = max(0.0, c.place_flash - dt * 2.0)
        if self._eat_cd > 0:
            self._eat_cd -= dt
        if self._hit_cd > 0:
            self._hit_cd -= dt

    def move(self, act, dt):
        c = self.critter
        if act == "L":
            c.heading -= c.turn_speed * dt
        elif act == "R":
            c.heading += c.turn_speed * dt
        elif act == "F":
            c.x += math.cos(c.heading) * c.speed * dt
            c.y += math.sin(c.heading) * c.speed * dt
        elif act == "B":
            c.x -= math.cos(c.heading) * c.speed * 0.6 * dt
            c.y -= math.sin(c.heading) * c.speed * 0.6 * dt
        elif act == "G":
            c.clamp = not c.clamp
            if (not c.clamp) and c.carrying is not None:
                # 松开钳子：食物掉在身前
                d = c.carrying
                c.carrying = None
                d.alive = True
                d.x, d.y = wrap(c.x + math.cos(c.heading) * (c.r + d.r + 2.0),
                                c.y + math.sin(c.heading) * (c.r + d.r + 2.0), self.w, self.h)
        elif act == "W":
            pass
        c.x, c.y = wrap(c.x, c.y, self.w, self.h)
        if c.carrying is not None:
            c.carrying.x, c.carrying.y = c.x, c.y

    def outcome(self, act=""):
        """返回 (ate, hit, placed)：
        ate    = 饥饿时吃到食物（靠近即吃，+1）
        hit    = 碰到毒刺（−1）
        placed = 夹着食物进入巢穴放下（延迟奖励 +1）
        """
        c = self.critter
        ate = hit = placed = False
        for d in self.dots:
            if not d.alive:
                continue
            dx, dy = torus_delta(c.x, c.y, d.x, d.y, self.w, self.h)
            dist = math.hypot(dx, dy)
            if d.kind == "food" and dist < c.r + d.r:
                if c.hungry() and c.carrying is None and self._eat_cd <= 0:
                    # 饥饿：直接吃
                    d.alive = False
                    c.satiety = min(1.0, c.satiety + EAT_GAIN)
                    self.eaten += 1
                    c.eat_flash = 1.0
                    ate = True
                    self._eat_cd = 0.5
                elif (not c.hungry()) and c.clamp and c.carrying is None:
                    # 饱食：钳子闭合才夹住
                    d.alive = False
                    c.carrying = d
            elif d.kind == "harm" and self._hit_cd <= 0 and dist < c.r + d.r:
                d.alive = False
                self.hits += 1
                c.hit_flash = 1.0
                hit = True
                self._hit_cd = 0.8
        if c.carrying is not None:
            if self.in_nest(c.x, c.y):
                d = c.carrying
                c.carrying = None
                c.clamp = False
                d.alive = False
                self.placed += 1
                c.place_flash = 1.0
                placed = True
        # 食物再生
        if sum(1 for d in self.dots if d.alive and d.kind == "food") < 5:
            self._spawn_food(1)
        # 毒刺再生
        if sum(1 for d in self.dots if d.alive and d.kind == "harm") < 3:
            self._spawn_harm(1)
        return ate, hit, placed
