"""
=====================================================
 HOLOGRAPHIC PORTAL SYSTEM  v2.0  --  SCI-FI EDITION
 Python 3.14 | OpenCV | MediaPipe Tasks API
=====================================================

KONTROL
  Buka telapak / PINCH ........ aktifkan portal
  Renggangkan jempol+telunjuk . portal MEMBESAR
  Dekatkan jempol+telunjuk .... portal MENGECIL
  Dua tangan .................. portal di tengah kedua telunjuk,
                                ukuran mengikuti jarak kedua tangan
  Kepal (FIST) ................ tutup portal
  F ........................... fullscreen on/off
  Q / ESC ..................... keluar

Suara robot (opsional): butuh robot_voice.py + `pip install pyttsx3`.
Jika tidak tersedia, program tetap jalan tanpa suara.

Butuh file  hand_landmarker.task  di folder yang sama.
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import random
import time
import os
from collections import deque

# Suara robot bersifat opsional: kalau robot_voice.py / pyttsx3 tidak ada,
# program tetap berjalan normal tanpa suara.
try:
    from robot_voice import RobotVoice
except ImportError as _voice_error:
    RobotVoice = None
    print(f"[Voice] Dinonaktifkan ({_voice_error}). Install dengan: pip install pyttsx3")

# =====================================================
# CONFIG
# =====================================================

MODEL = "hand_landmarker.task"
WINDOW = "HOLOGRAPHIC PORTAL SYSTEM"

CAMERA_ID = 0
FRAME_W, FRAME_H = 960, 540

MIN_SIZE = 110              # diameter portal terkecil (px)
MAX_SIZE = 420              # diameter portal terbesar (px)

# Rasio jarak jempol-telunjuk terhadap ukuran telapak -> ukuran portal
PINCH_RATIO_MIN = 0.12
PINCH_RATIO_MAX = 1.35

FIST_HOLD_FRAMES = 6        # kepalan harus bertahan sekian frame untuk menutup portal

VOICE_ENABLED = True        # False = matikan suara robot
VOICE_HOLD_SECONDS = 0.4    # gesture harus stabil sekian detik sebelum diucapkan
VOICE_COOLDOWN = 2.5        # kalimat yang sama tidak diulang sebelum sekian detik
BLOOM_STRENGTH = 0.55       # kekuatan efek cahaya (glow)

# =====================================================
# WARNA (BGR) -- palet neon hologram
# =====================================================

CYAN = (255, 235, 40)
BLUE = (255, 130, 25)
ICE = (255, 255, 225)
PURPLE = (255, 70, 170)
PINK = (230, 70, 255)
WHITE = (255, 255, 255)
GREEN = (120, 255, 150)
RED = (80, 80, 255)
AMBER = (40, 190, 255)
DARK = (22, 14, 10)

PALETTE = [CYAN, BLUE, ICE, PURPLE, PINK]

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX


# =====================================================
# UTILITAS
# =====================================================

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def shade(color, k):
    """Redupkan warna (k = 0..1)."""
    k = clamp(k, 0.0, 1.0)
    return (int(color[0] * k), int(color[1] * k), int(color[2] * k))


def mix(c1, c2, t):
    t = clamp(t, 0.0, 1.0)
    return (
        int(lerp(c1[0], c2[0], t)),
        int(lerp(c1[1], c2[1], t)),
        int(lerp(c1[2], c2[2], t)),
    )


def ipt(p):
    return (int(round(p[0])), int(round(p[1])))


def put(frame, text, org, color=CYAN, scale=0.4, thick=1, font=FONT):
    """Teks dengan bayangan hitam tipis supaya selalu terbaca."""
    org = ipt(org)
    sh = thick if scale < 0.5 else thick + 1
    cv2.putText(frame, text, (org[0] + 1, org[1] + 1), font, scale,
                (0, 0, 0), sh, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, scale, color, thick, cv2.LINE_AA)


def text_width(text, scale, font=FONT, thick=1):
    return cv2.getTextSize(text, font, scale, thick)[0][0]


# =====================================================
# PRIMITIF NEON (digambar ke layer "fx" yang bersifat additive)
# =====================================================

def neon_line(fx, p1, p2, color, thick=1, core=ICE):
    cv2.line(fx, p1, p2, shade(color, 0.28), thick + 5, cv2.LINE_AA)
    cv2.line(fx, p1, p2, color, thick + 1, cv2.LINE_AA)
    cv2.line(fx, p1, p2, core, 1, cv2.LINE_AA)


def neon_poly(fx, pts, color, thick=1, closed=True, halo=True):
    p = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    if halo:
        cv2.polylines(fx, [p], closed, shade(color, 0.30), thick + 4, cv2.LINE_AA)
    cv2.polylines(fx, [p], closed, color, thick, cv2.LINE_AA)


def bloom(fx, strength=BLOOM_STRENGTH):
    """Cahaya lembut di sekitar objek neon (blur di resolusi 1/4 supaya cepat)."""
    h, w = fx.shape[:2]
    small = cv2.resize(fx, (max(1, w // 4), max(1, h // 4)),
                       interpolation=cv2.INTER_AREA)
    g1 = cv2.GaussianBlur(small, (0, 0), 2.5)
    g2 = cv2.GaussianBlur(small, (0, 0), 7.0)
    g = cv2.addWeighted(g1, strength * 1.1, g2, strength * 1.5, 0)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)


# =====================================================
# MATEMATIKA 3D RINGAN
# =====================================================

def rot_matrix(ax, ay, az):
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


class Projector:
    """Proyeksi perspektif: z positif = menjauh dari kamera."""

    def __init__(self, cx, cy, radius, rot):
        self.cx = cx
        self.cy = cy
        self.rot = rot
        self.d = radius * 3.2

    def project(self, pts, with_scale=False):
        p = pts @ self.rot.T
        s = self.d / (self.d + p[:, 2])
        xy = np.stack([self.cx + p[:, 0] * s, self.cy + p[:, 1] * s], axis=1)
        return (xy, s) if with_scale else xy


def circle3d(r, z=0.0, n=64, start=0.0, end=math.tau):
    a = np.linspace(start, end, n)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, float(z))], axis=1)


# =====================================================
# HAND TRACKING
# =====================================================

TIPS = (4, 8, 12, 16, 20)

# (daftar sambungan, warna) per jari
FINGER_STYLES = [
    (((0, 1), (1, 2), (2, 3), (3, 4)), PINK),
    (((5, 6), (6, 7), (7, 8)), CYAN),
    (((9, 10), (10, 11), (11, 12)), (255, 210, 90)),
    (((13, 14), (14, 15), (15, 16)), BLUE),
    (((17, 18), (18, 19), (19, 20)), PURPLE),
    (((0, 5), (5, 9), (9, 13), (13, 17), (0, 17)), BLUE),
]

# Garis jaring tipis di telapak (efek wireframe holografik)
PALM_MESH = [(0, 9), (0, 13), (5, 13), (9, 17), (1, 5), (2, 5)]

TIP_COLORS = {4: PINK, 8: CYAN, 12: (255, 210, 90), 16: BLUE, 20: PURPLE}


def recognize_gesture(pts, scale):
    wrist = pts[0]
    ext = []
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        ext.append(math.dist(pts[tip], wrist) > math.dist(pts[pip], wrist) * 1.08)

    n = sum(ext)
    pinch = math.dist(pts[4], pts[8]) / scale

    if pinch < 0.30 and sum(ext[1:]) >= 1:
        return "PINCH"
    if n == 0:
        return "FIST"
    if ext[0] and n == 1:
        return "POINT"
    if n >= 3:
        return "OPEN PALM"
    return "TRACKING"


class Hand:
    def __init__(self, pts, score=0.0):
        self.pts = pts
        self.score = score
        self.scale = max(20.0, math.dist(pts[0], pts[9]))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.bbox = (min(xs), min(ys), max(xs), max(ys))
        ids = (0, 5, 9, 13, 17)
        self.center = (
            sum(pts[i][0] for i in ids) / len(ids),
            sum(pts[i][1] for i in ids) / len(ids),
        )
        self.gesture = recognize_gesture(pts, self.scale)


def extract_hands(results, w, h):
    hands = []
    for i, lm in enumerate(results.hand_landmarks or []):
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        score = 0.0
        try:
            score = float(results.handedness[i][0].score)
        except Exception:
            pass
        hands.append(Hand(pts, score))
    return hands


def draw_hand(fx, pts, t):
    # wireframe telapak
    for a, b in PALM_MESH:
        cv2.line(fx, pts[a], pts[b], shade(BLUE, 0.28), 1, cv2.LINE_AA)

    # tulang neon
    for conns, color in FINGER_STYLES:
        for a, b in conns:
            neon_line(fx, pts[a], pts[b], color, 1)

    # sendi bercahaya
    for i, (x, y) in enumerate(pts):
        if i in TIPS:
            color = TIP_COLORS[i]
            pulse = 6 + 2 * math.sin(t * 6.0 + i)
            cv2.circle(fx, (x, y), int(pulse + 4), shade(color, 0.30), -1, cv2.LINE_AA)
            cv2.circle(fx, (x, y), int(pulse), color, 1, cv2.LINE_AA)
            cv2.circle(fx, (x, y), 3, ICE, -1, cv2.LINE_AA)
        else:
            cv2.circle(fx, (x, y), 6, shade(CYAN, 0.28), -1, cv2.LINE_AA)
            cv2.circle(fx, (x, y), 3, CYAN, -1, cv2.LINE_AA)
            cv2.circle(fx, (x, y), 1, WHITE, -1, cv2.LINE_AA)


def draw_trail(fx, trail, color):
    pts = list(trail)
    n = len(pts)
    for i in range(1, n):
        f = i / n
        thick = 2 if f > 0.6 else 1
        cv2.line(fx, pts[i - 1], pts[i], shade(color, f * 0.85), thick, cv2.LINE_AA)


def draw_bracket(fx, box, color, pad=22, length=16):
    x1, y1, x2, y2 = box
    x1 -= pad
    y1 -= pad
    x2 += pad
    y2 += pad
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                             (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(fx, (px, py), (px + dx * length, py), color, 2, cv2.LINE_AA)
        cv2.line(fx, (px, py), (px, py + dy * length), color, 2, cv2.LINE_AA)
    return x1, y1


def draw_beam(fx, p1, p2, color, t):
    """Garis kontrol antara dua titik (jempol-telunjuk atau dua telunjuk)."""
    p1 = ipt(p1)
    p2 = ipt(p2)
    neon_line(fx, p1, p2, color, 1)

    length = math.dist(p1, p2)
    if length > 24:
        step = 16.0
        offset = (t * 60.0) % step
        n = int((length - offset) // step)
        for k in range(n + 1):
            s = (offset + k * step) / length
            x = lerp(p1[0], p2[0], s)
            y = lerp(p1[1], p2[1], s)
            cv2.circle(fx, ipt((x, y)), 2, WHITE, -1, cv2.LINE_AA)

    # penanda titik tengah (pusat portal)
    mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    a = t * 2.0
    diamond = np.array([
        [mx + 9 * math.cos(a + k * math.pi / 2), my + 9 * math.sin(a + k * math.pi / 2)]
        for k in range(4)
    ])
    neon_poly(fx, diamond, color, 1, True)


# =====================================================
# PARTIKEL
# =====================================================

class SparkSystem:
    """Percikan bebas (dari ujung jari, tepi portal, dan ledakan buka/tutup)."""

    LIMIT = 360

    def __init__(self):
        self.p = []

    def emit(self, x, y, n=1, speed=(0.4, 2.2), life=(18, 40),
             colors=(CYAN, ICE, PURPLE, BLUE, PINK), angle=None, spread=math.tau):
        for _ in range(n):
            if len(self.p) >= self.LIMIT:
                return
            if angle is None:
                ang = random.uniform(0, math.tau)
            else:
                ang = angle + random.uniform(-spread / 2, spread / 2)
            sp = random.uniform(*speed)
            lf = random.randint(*life)
            self.p.append([
                float(x), float(y),
                math.cos(ang) * sp, math.sin(ang) * sp,
                lf, lf, random.choice(colors), random.choice((1, 1, 2, 2, 3)),
            ])

    def burst(self, x, y, n=90):
        self.emit(x, y, n, speed=(1.5, 7.0), life=(22, 55))

    def update_draw(self, fx):
        alive = []
        for s in self.p:
            x0, y0 = s[0], s[1]
            s[0] += s[2]
            s[1] += s[3]
            s[2] *= 0.95
            s[3] = s[3] * 0.95 - 0.03
            s[4] -= 1
            if s[4] <= 0:
                continue
            f = s[4] / s[5]
            col = shade(s[6], f)
            cv2.line(fx, ipt((x0, y0)), ipt((s[0], s[1])), shade(col, 0.55), 1, cv2.LINE_AA)
            r = max(1, int(round(s[7] * f)))
            cv2.circle(fx, ipt((s[0], s[1])), r, col, -1, cv2.LINE_AA)
            alive.append(s)
        self.p = alive


class PortalParticles:
    """Partikel yang mengorbit portal + partikel yang tersedot spiral ke inti.
    Posisi dihitung dari waktu (tanpa state), jadi otomatis mengikuti portal."""

    def __init__(self, n_orbit=64, n_vortex=48, seed=3):
        rng = np.random.default_rng(seed)
        self.n_o = n_orbit
        self.o_base = rng.uniform(0, math.tau, n_orbit)
        self.o_rad = rng.uniform(0.45, 1.45, n_orbit)
        self.o_h = rng.uniform(-0.4, 0.5, n_orbit)
        self.o_spd = rng.uniform(0.35, 1.5, n_orbit) * rng.choice([-1, 1], n_orbit, p=[0.25, 0.75])
        self.o_size = rng.integers(1, 4, n_orbit)
        self.o_phase = rng.uniform(0, math.tau, n_orbit)
        self.o_col = rng.integers(0, len(PALETTE), n_orbit)

        self.n_v = n_vortex
        self.v_base = rng.uniform(0, math.tau, n_vortex)
        self.v_off = rng.uniform(0, 1, n_vortex)
        self.v_spd = rng.uniform(0.12, 0.30, n_vortex)
        self.v_col = rng.integers(0, len(PALETTE), n_vortex)

    def draw(self, fx, prj, R, depth, t):
        # ---------- orbit ----------
        a = self.o_base + t * self.o_spd
        a2 = a - np.sign(self.o_spd) * 0.20
        pos = np.stack([R * self.o_rad * np.cos(a), R * self.o_rad * np.sin(a), R * self.o_h], axis=1)
        tail = np.stack([R * self.o_rad * np.cos(a2), R * self.o_rad * np.sin(a2), R * self.o_h], axis=1)
        p, s = prj.project(pos, True)
        q = prj.project(tail)
        bright = (0.55 + 0.45 * np.sin(t * 5.0 + self.o_phase)) * np.clip((s - 0.85) * 3.0 + 0.35, 0.25, 1.0)
        pl = p.astype(np.int32).tolist()
        ql = q.astype(np.int32).tolist()
        for i in range(self.n_o):
            col = shade(PALETTE[int(self.o_col[i])], float(bright[i]))
            cv2.line(fx, tuple(ql[i]), tuple(pl[i]), shade(col, 0.6), 1, cv2.LINE_AA)
            cv2.circle(fx, tuple(pl[i]), int(self.o_size[i]), col, -1, cv2.LINE_AA)

        # ---------- vortex (tersedot ke inti) ----------
        ph = (t * self.v_spd + self.v_off) % 1.0
        ph2 = np.clip(ph - 0.035, 0.0, 1.0)

        def vortex_pos(phase):
            rn = (1.0 - phase) * 1.35
            ang = self.v_base + t * 0.5 + phase ** 1.5 * 7.0
            return np.stack([R * rn * np.cos(ang), R * rn * np.sin(ang), phase * depth * 0.9], axis=1)

        vp = prj.project(vortex_pos(ph)).astype(np.int32).tolist()
        vq = prj.project(vortex_pos(ph2)).astype(np.int32).tolist()
        vb = np.clip(ph * 1.5, 0.15, 1.0) * np.clip((1.0 - ph) * 12.0, 0.0, 1.0)
        for i in range(self.n_v):
            col = shade(PALETTE[int(self.v_col[i])], float(vb[i]))
            cv2.line(fx, tuple(vq[i]), tuple(vp[i]), shade(col, 0.7), 1, cv2.LINE_AA)
            cv2.circle(fx, tuple(vp[i]), 1 if ph[i] < 0.7 else 2, col, -1, cv2.LINE_AA)


class HandAura:
    """Kunang-kunang cahaya yang mengorbit telapak tangan."""

    def __init__(self, n=14, seed=5):
        rng = np.random.default_rng(seed)
        self.n = n
        self.base = rng.uniform(0, math.tau, n)
        self.rad = rng.uniform(1.0, 2.0, n)
        self.spd = rng.uniform(0.8, 2.4, n) * rng.choice([-1, 1], n)
        self.tilt = rng.uniform(0, math.pi, n)
        self.ecc = rng.uniform(0.35, 0.8, n)
        self.col = rng.integers(0, len(PALETTE), n)
        self.size = rng.integers(1, 4, n)

    def _pos(self, a, center, scale, t):
        x0 = scale * self.rad * np.cos(a)
        y0 = scale * self.rad * self.ecc * np.sin(a)
        tl = self.tilt + t * 0.35
        ct, st = np.cos(tl), np.sin(tl)
        x = center[0] + x0 * ct - y0 * st
        y = center[1] + x0 * st + y0 * ct
        return np.stack([x, y], axis=1)

    def draw(self, fx, center, scale, t, offset=0.0):
        a = self.base + t * self.spd + offset
        a2 = a - np.sign(self.spd) * 0.25
        p = self._pos(a, center, scale, t).astype(np.int32).tolist()
        q = self._pos(a2, center, scale, t).astype(np.int32).tolist()
        depth = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(a))
        for i in range(self.n):
            col = shade(PALETTE[int(self.col[i])], float(depth[i]))
            cv2.line(fx, tuple(q[i]), tuple(p[i]), shade(col, 0.6), 1, cv2.LINE_AA)
            cv2.circle(fx, tuple(p[i]), int(self.size[i]), col, -1, cv2.LINE_AA)


# =====================================================
# PORTAL 3D
# =====================================================

def draw_arcs(fx, prj, radius, z, count, arc_len, rot, color, thick):
    for i in range(count):
        s = rot + i * math.tau / count
        pts = prj.project(circle3d(radius, z, 18, s, s + arc_len))
        neon_poly(fx, pts, color, thick, closed=False)


def draw_polygon3d(fx, prj, radius, z, sides, rot, color, thick=1):
    pts = prj.project(circle3d(radius, z, sides + 1, rot, rot + math.tau))
    neon_poly(fx, pts, color, thick, closed=False)


def draw_ticks(fx, prj, R, t):
    n = 72
    idx = np.arange(n)
    a = idx * math.tau / n + t * 0.18
    is_long = (idx % 6 == 0)
    r_in = R * 1.13
    r_out = R * np.where(is_long, 1.21, 1.17)
    z = np.zeros(n)
    inner = np.stack([r_in * np.cos(a), r_in * np.sin(a), z], axis=1)
    outer = np.stack([r_out * np.cos(a), r_out * np.sin(a), z], axis=1)
    pi = prj.project(inner).astype(np.int32).tolist()
    po = prj.project(outer).astype(np.int32).tolist()
    for i in range(n):
        cv2.line(fx, tuple(pi[i]), tuple(po[i]),
                 shade(BLUE, 0.95 if is_long[i] else 0.5), 1, cv2.LINE_AA)


def draw_portal(fx, ps, t, labels):
    """Portal hologram berlapis (corong 3D). Mengembalikan (proyektor, R, depth) atau None."""
    amt = smoothstep(ps.open_amt)
    R = ps.size * 0.5 * amt
    if R < 6:
        return None

    h, w = fx.shape[:2]
    cx, cy = ps.center

    # Portal bergoyang halus di ruang 3D
    rot = rot_matrix(0.33 * math.sin(t * 0.8), 0.33 * math.cos(t * 0.62), 0.0)
    prj = Projector(cx, cy, R, rot)
    depth = R * 1.5

    # ---- 1. permukaan hologram (gradasi radial bertahap) ----
    steps = 9
    for k in range(steps):
        f = 1.0 - k / steps
        pts = prj.project(circle3d(R * 0.96 * f, 0.0, 48))
        inten = 0.04 + 0.20 * (k / steps) ** 2
        cv2.fillPoly(fx, [np.round(pts).astype(np.int32)],
                     shade(mix(BLUE, CYAN, k / steps), inten))

    # ---- 2. lengan spiral (pusaran) ----
    for arm in range(3):
        rn = np.linspace(0.06, 0.92, 36)
        ang = arm * math.tau / 3 + t * 1.1 + rn * 4.2
        pts = np.stack([R * rn * np.cos(ang), R * rn * np.sin(ang), (1 - rn) * depth * 0.9], axis=1)
        neon_poly(fx, prj.project(pts), shade(mix(PURPLE, CYAN, arm / 2), 0.85), 1,
                  closed=False, halo=False)

    # ---- 3. corong: cincin mengalir ke dalam + rusuk ----
    taper = 0.70
    for k in range(12):
        a = k * math.tau / 12 + t * 0.15
        p0 = [R * 0.94 * math.cos(a), R * 0.94 * math.sin(a), 0.0]
        p1 = [R * 0.94 * (1 - taper) * math.cos(a), R * 0.94 * (1 - taper) * math.sin(a), depth]
        e = prj.project(np.array([p0, p1]))
        cv2.line(fx, ipt(e[0]), ipt(e[1]), shade(BLUE, 0.35), 1, cv2.LINE_AA)

    n_rings = 7
    for i in range(n_rings):
        ph = (i / n_rings + t * 0.18) % 1.0
        fade = (1 - ph) ** 1.3 * smoothstep(ph * 8)
        col = shade(mix(CYAN, PURPLE, ph), fade * 0.95)
        pts = prj.project(circle3d(R * 0.94 * (1 - taper * ph), ph * depth, 72))
        neon_poly(fx, pts, col, 1, True, halo=fade > 0.35)

    # ---- 4. cincin luar berlapis ----
    neon_poly(fx, prj.project(circle3d(R, 0.0, 96)), CYAN, 2)
    neon_poly(fx, prj.project(circle3d(R * 0.93, 0.0, 96)), BLUE, 1)
    draw_arcs(fx, prj, R * 1.09, 0.0, 3, math.radians(70), t * 0.9, CYAN, 2)
    draw_arcs(fx, prj, R * 0.86, -0.05 * R, 8, math.radians(22), -t * 1.3, PURPLE, 2)
    draw_arcs(fx, prj, R * 0.72, 0.08 * R, 2, math.radians(140), t * 0.5, ICE, 1)
    draw_ticks(fx, prj, R, t)

    # ---- 5. bentuk geometri melayang (di depan permukaan -> efek paralaks) ----
    draw_polygon3d(fx, prj, R * 0.55, -0.12 * R, 6, t * 0.7, CYAN, 1)
    draw_polygon3d(fx, prj, R * 0.40, -0.20 * R, 3, -t * 0.9, PINK, 1)
    draw_polygon3d(fx, prj, R * 0.40, -0.20 * R, 3, -t * 0.9 + math.pi / 3, CYAN, 1)

    # ---- 6. sinar cahaya di luar cincin ----
    n_rays = 24
    ang = np.arange(n_rays) * math.tau / n_rays + t * 0.1
    flick = 0.5 + 0.5 * np.sin(t * 3.0 + np.arange(n_rays) * 2.1)
    r0 = R * 1.25
    r1 = R * (1.25 + 0.10 + 0.22 * flick)
    z = np.zeros(n_rays)
    e0 = prj.project(np.stack([r0 * np.cos(ang), r0 * np.sin(ang), z], axis=1)).astype(np.int32).tolist()
    e1 = prj.project(np.stack([r1 * np.cos(ang), r1 * np.sin(ang), z], axis=1)).astype(np.int32).tolist()
    for i in range(n_rays):
        cv2.line(fx, tuple(e0[i]), tuple(e1[i]), shade(CYAN, 0.25 + 0.55 * float(flick[i])), 1, cv2.LINE_AA)

    # ---- 7. inti energi (ikut bergeser saat portal miring) ----
    core = prj.project(np.array([[0.0, 0.0, depth * 0.85]]))[0]
    cc = ipt(core)
    pulse = 0.5 + 0.5 * math.sin(t * 4.0)
    cr = max(3.0, R * 0.07 * (0.85 + 0.3 * pulse))
    cv2.circle(fx, cc, int(cr * 2.8), shade(CYAN, 0.30), 1, cv2.LINE_AA)
    cv2.circle(fx, cc, int(cr * 1.8), shade(BLUE, 0.65), -1, cv2.LINE_AA)
    cv2.circle(fx, cc, int(cr * 1.2), CYAN, -1, cv2.LINE_AA)
    cv2.circle(fx, cc, max(2, int(cr * 0.6)), WHITE, -1, cv2.LINE_AA)
    for k in range(8):
        a = k * math.tau / 8 + t * 1.2
        ln = cr * (2.3 + 1.6 * math.sin(t * 5.0 + k * 1.7) ** 2)
        cv2.line(fx, cc, ipt((cc[0] + ln * math.cos(a), cc[1] + ln * math.sin(a))),
                 shade(ICE, 0.85), 1, cv2.LINE_AA)

    # ---- 8. anotasi (garis penunjuk + label) ----
    PW, RW = hud_metrics(w)
    x_lo, x_hi = 14 + PW + 10, w - 14 - RW - 10
    side = -1 if cx > w * 0.5 else 1
    vdir = 1 if (cy - R * 0.8) < 110 else -1       # label turun jika portal dekat judul
    th = math.radians(vdir * 38)
    a_l = th if side > 0 else math.pi - th
    p0 = prj.project(np.array([[R * 1.24 * math.cos(a_l), R * 1.24 * math.sin(a_l), 0.0]]))[0]
    p1x = p0[0] + side * 34
    p1x = clamp(p1x, x_lo, x_hi - 110) if side > 0 else clamp(p1x, x_lo + 110, x_hi)
    p1 = (p1x, clamp(p0[1] + vdir * 30, 84, h - 44))
    p2 = (p1[0] + side * 110, p1[1])
    cv2.line(fx, ipt(p0), ipt(p1), shade(CYAN, 0.75), 1, cv2.LINE_AA)
    cv2.line(fx, ipt(p1), ipt(p2), shade(CYAN, 0.75), 1, cv2.LINE_AA)
    cv2.circle(fx, ipt(p0), 3, CYAN, -1, cv2.LINE_AA)
    tx = min(p1[0], p2[0]) + 3
    labels.append(("PORTAL-01", (tx, p1[1] - 6), CYAN, 0.36))
    labels.append((f"DIA {int(ps.size)} PX", (tx, p1[1] + 14), ICE, 0.34))

    return prj, R, depth


# =====================================================
# STATE PORTAL & INTERAKSI
# =====================================================

class PortalState:
    def __init__(self):
        self.active = False
        self.open_amt = 0.0
        self.center = [480.0, 270.0]
        self.size = 200.0
        self.target_center = (480.0, 270.0)
        self.target_size = 200.0
        self.size_vel = 0.0
        self.fist_frames = 0
        self.mode = "OFFLINE"

    def update(self, hands, w, h):
        was_active = self.active
        gesture_text = "NO HAND"
        n = len(hands)

        if n == 1:
            hd = hands[0]
            gesture_text = hd.gesture

            if hd.gesture == "FIST":
                self.fist_frames += 1
            else:
                self.fist_frames = 0
                if hd.gesture in ("OPEN PALM", "PINCH"):
                    self.active = True

            if self.active and hd.gesture != "FIST":
                thumb, index = hd.pts[4], hd.pts[8]
                self.target_center = ((thumb[0] + index[0]) / 2, (thumb[1] + index[1]) / 2)
                # jauh = besar, dekat = kecil (dinormalisasi ukuran telapak,
                # jadi tidak terpengaruh jarak tangan ke kamera)
                ratio = math.dist(thumb, index) / hd.scale
                k = clamp((ratio - PINCH_RATIO_MIN) / (PINCH_RATIO_MAX - PINCH_RATIO_MIN), 0.0, 1.0)
                self.target_size = lerp(MIN_SIZE, MAX_SIZE, k)

        elif n >= 2:
            a, b = hands[0], hands[1]
            if a.gesture == "FIST" and b.gesture == "FIST":
                self.fist_frames += 1
                gesture_text = "DOUBLE FIST"
            else:
                self.fist_frames = 0
                self.active = True
                gesture_text = "TWO HAND CONTROL"
                pa, pb = a.pts[8], b.pts[8]
                self.target_center = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
                self.target_size = clamp(math.dist(pa, pb) * 0.9, MIN_SIZE, MAX_SIZE)
        else:
            self.fist_frames = 0

        if self.fist_frames >= FIST_HOLD_FRAMES:
            self.active = False

        self.target_center = (
            clamp(self.target_center[0], 0, w),
            clamp(self.target_center[1], 0, h),
        )

        # smoothing
        prev_size = self.size
        if self.active and not was_active:
            self.center = [self.target_center[0], self.target_center[1]]
            self.size = self.target_size
            prev_size = self.size
        else:
            self.center[0] = lerp(self.center[0], self.target_center[0], 0.35)
            self.center[1] = lerp(self.center[1], self.target_center[1], 0.35)
            self.size = lerp(self.size, self.target_size, 0.25)

        self.open_amt += ((1.0 if self.active else 0.0) - self.open_amt) * 0.14
        self.size_vel = 0.8 * self.size_vel + 0.2 * (self.size - prev_size)

        if not self.active:
            self.mode = "OFFLINE"
        elif self.size_vel > 1.2:
            self.mode = "EXPANDING"
        elif self.size_vel < -1.2:
            self.mode = "CONTRACTING"
        else:
            self.mode = "STABLE"

        return gesture_text


# =====================================================
# BACKGROUND FUTURISTIK
# =====================================================

class Circuit:
    """Jalur sirkuit dengan pulsa cahaya yang berjalan di atasnya."""

    def __init__(self, pts, speed, offset):
        self.pts = np.array(pts, dtype=np.float32)
        seg = np.diff(self.pts, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.total = float(self.cum[-1])
        self.speed = speed
        self.offset = offset

    def point_at(self, s):
        s = s % self.total
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(max(i, 0), len(self.seg_len) - 1)
        f = (s - self.cum[i]) / max(float(self.seg_len[i]), 1e-6)
        p = self.pts[i] + (self.pts[i + 1] - self.pts[i]) * f
        return int(p[0]), int(p[1])

    def draw(self, fx, t):
        s = self.offset + t * self.speed
        for k in range(7):
            q = self.point_at(s - k * 7.0)
            cv2.circle(fx, q, 2 if k == 0 else 1, shade(CYAN, 1.0 - k / 7.0), -1, cv2.LINE_AA)


def build_circuits(w, h, count=16, seed=7):
    rng = random.Random(seed)
    dirs = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    circuits = []
    for _ in range(count):
        zone = rng.random()
        if zone < 0.35:
            x, y = rng.uniform(0.02, 0.30) * w, rng.uniform(0.05, 0.95) * h
        elif zone < 0.70:
            x, y = rng.uniform(0.70, 0.98) * w, rng.uniform(0.05, 0.95) * h
        elif zone < 0.85:
            x, y = rng.uniform(0.05, 0.95) * w, rng.uniform(0.02, 0.14) * h
        else:
            x, y = rng.uniform(0.05, 0.95) * w, rng.uniform(0.86, 0.98) * h
        x, y = round(x / 20) * 20, round(y / 20) * 20

        d = rng.choice([0, 2, 4, 6])
        pts = [(x, y)]
        for _ in range(rng.randint(3, 6)):
            length = rng.choice([40, 60, 80, 100, 140])
            dx, dy = dirs[d]
            if dx != 0 and dy != 0:
                length = int(length * 0.7)
            x = clamp(x + dx * length, 6, w - 6)
            y = clamp(y + dy * length, 6, h - 6)
            if (x, y) != pts[-1]:
                pts.append((x, y))
            d = (d + rng.choice([-1, 1])) % 8
        if len(pts) >= 3:
            circuits.append(Circuit(pts, rng.uniform(70, 150), rng.uniform(0, 500)))
    return circuits


class Scene:
    """Latar statis (grid, sirkuit, vinyet, scanline) yang dibuat sekali saja."""

    def __init__(self):
        self.size = None

    def ensure(self, w, h):
        if self.size == (w, h):
            return
        self.size = (w, h)

        # --- topeng warna: tint biru gelap + vinyet + scanline ---
        ys, xs = np.mgrid[0:h, 0:w]
        nx = (xs.astype(np.float32) - w / 2) / (w / 2)
        ny = (ys.astype(np.float32) - h / 2) / (h / 2)
        vig = np.clip(1.15 - 0.55 * (nx * nx + ny * ny), 0.28, 1.0)
        scan = np.where((np.arange(h) % 3) == 0, 0.88, 1.0).astype(np.float32)[:, None]
        tint = np.array([0.90, 0.68, 0.48], dtype=np.float32)
        self.mask = np.clip((vig * scan)[..., None] * tint[None, None, :] * 255, 0, 255).astype(np.uint8)

        # --- overlay statis ---
        ov = np.zeros((h, w, 3), dtype=np.uint8)
        minor, major = (38, 26, 8), (80, 56, 14)
        x0, y0 = w // 2, h // 2
        for x in range(x0 % 40, w, 40):
            cv2.line(ov, (x, 0), (x, h), major if (x - x0) % 160 == 0 else minor, 1)
        for y in range(y0 % 40, h, 40):
            cv2.line(ov, (0, y), (w, y), major if (y - y0) % 160 == 0 else minor, 1)
        for x in range(x0 % 160, w, 160):
            for y in range(y0 % 160, h, 160):
                cv2.line(ov, (x - 5, y), (x + 5, y), (150, 105, 30), 1)
                cv2.line(ov, (x, y - 5), (x, y + 5), (150, 105, 30), 1)

        # jalur sirkuit
        self.circuits = build_circuits(w, h)
        for c in self.circuits:
            cv2.polylines(ov, [c.pts.astype(np.int32).reshape(-1, 1, 2)], False,
                          (95, 66, 16), 1, cv2.LINE_AA)
            sx, sy = int(c.pts[0][0]), int(c.pts[0][1])
            ex, ey = int(c.pts[-1][0]), int(c.pts[-1][1])
            cv2.circle(ov, (sx, sy), 3, (150, 105, 30), 1, cv2.LINE_AA)
            cv2.circle(ov, (ex, ey), 4, (150, 105, 30), 1, cv2.LINE_AA)
            cv2.circle(ov, (ex, ey), 1, (230, 190, 60), -1, cv2.LINE_AA)

        # penggaris di tepi atas & bawah
        for x in range(0, w, 10):
            ln = 12 if x % 100 == 0 else (7 if x % 50 == 0 else 4)
            cv2.line(ov, (x, 0), (x, ln), (130, 92, 26), 1)
            cv2.line(ov, (x, h - 1), (x, h - 1 - ln), (130, 92, 26), 1)

        # sudut layar
        L = 28
        for (px, py, dx, dy) in ((6, 6, 1, 1), (w - 7, 6, -1, 1), (6, h - 7, 1, -1), (w - 7, h - 7, -1, -1)):
            cv2.line(ov, (px, py), (px + dx * L, py), shade(CYAN, 0.6), 2, cv2.LINE_AA)
            cv2.line(ov, (px, py), (px, py + dy * L), shade(CYAN, 0.6), 2, cv2.LINE_AA)
        self.overlay = ov

        # --- pita scan (gradasi: atas redup -> bawah terang) ---
        rows = 56
        band = np.zeros((rows, w, 3), dtype=np.uint8)
        for i in range(rows):
            band[i, :] = shade(CYAN, 0.16 * (i / (rows - 1)) ** 2.2)
        band[-1, :] = shade(CYAN, 0.45)
        self.scan_band = band

    def draw_pulses(self, fx, t):
        for c in self.circuits:
            c.draw(fx, t)

    def draw_scan(self, fx, t):
        h = fx.shape[0]
        rows = self.scan_band.shape[0]
        y = int(((t / 3.6) % 1.0) * (h + rows)) - rows
        y0, y1 = max(y, 0), min(y + rows, h)
        if y1 > y0:
            fx[y0:y1] = cv2.add(fx[y0:y1], self.scan_band[y0 - y:y1 - y])


def carve(out, layer, amount=0.6):
    """Gelapkan area di sekitar garis tangan supaya menonjol di atas portal yang terang."""
    h, w = layer.shape[:2]
    g = cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 4)
    m = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.convertScaleAbs(m, alpha=6.0)
    dim = cv2.convertScaleAbs(m, alpha=-amount, beta=255)
    return cv2.multiply(out, cv2.merge([dim, dim, dim]), scale=1.0 / 255.0)


def compose(frame, scene, fx, fx_hand=None):
    out = cv2.multiply(frame, scene.mask, scale=1.0 / 255.0)
    out = cv2.add(out, scene.overlay)
    out = cv2.add(out, fx)
    out = cv2.add(out, bloom(fx))
    if fx_hand is not None:
        out = carve(out, fx_hand)
        out = cv2.add(out, fx_hand)
        out = cv2.add(out, bloom(fx_hand, 0.6))
    return out


# =====================================================
# HUD DASHBOARD
# =====================================================

GESTURE_COLORS = {
    "OPEN PALM": GREEN,
    "PINCH": AMBER,
    "FIST": RED,
    "POINT": CYAN,
    "TRACKING": ICE,
    "TWO HAND CONTROL": PINK,
    "DOUBLE FIST": RED,
    "NO HAND": (150, 120, 70),
}

MODE_COLORS = {
    "EXPANDING": GREEN,
    "CONTRACTING": AMBER,
    "STABLE": CYAN,
    "OFFLINE": (150, 120, 70),
}


def hud_metrics(w):
    """Lebar panel kiri & kanan -- dipakai HUD dan penempatan label."""
    return int(clamp(w * 0.215, 190, 240)), 62


def panel(frame, x, y, w, h, accent=CYAN, alpha=0.64):
    H, W = frame.shape[:2]
    x2, y2 = min(x + w, W - 1), min(y + h, H - 1)
    roi = frame[y:y2, x:x2]
    dark = np.full_like(roi, DARK)
    frame[y:y2, x:x2] = cv2.addWeighted(roi, 1 - alpha, dark, alpha, 0)
    cv2.rectangle(frame, (x, y), (x2, y2), shade(accent, 0.35), 1)
    L = 16
    for (px, py, dx, dy) in ((x, y, 1, 1), (x2, y, -1, 1), (x, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(frame, (px, py), (px + dx * L, py), accent, 2, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * L), accent, 2, cv2.LINE_AA)


def section(frame, x, y, w, title):
    put(frame, title, (x, y), shade(CYAN, 0.72), 0.34)
    cv2.line(frame, (x, y + 6), (x + w, y + 6), shade(BLUE, 0.5), 1, cv2.LINE_AA)


def row(frame, x, y, w, label, value, color):
    put(frame, label, (x, y), (160, 130, 80), 0.36)
    put(frame, value, (x + w - text_width(value, 0.4), y), color, 0.4)


def draw_sparkline(frame, x, y, w, h, values, vmax):
    cv2.rectangle(frame, (x, y), (x + w, y + h), shade(BLUE, 0.4), 1)
    n = len(values)
    if n < 2:
        return
    pts = []
    for i, v in enumerate(values):
        px = x + 2 + i * (w - 4) / (values.maxlen - 1)
        py = y + h - 2 - clamp(v / vmax, 0, 1) * (h - 4)
        pts.append([px, py])
    arr = np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [arr], False, CYAN, 1, cv2.LINE_AA)
    cv2.circle(frame, tuple(arr[-1][0].tolist()), 2, WHITE, -1, cv2.LINE_AA)


def draw_hud(frame, hud, t):
    h, w = frame.shape[:2]
    blink = int(t * 2.5) % 2 == 0

    # ================= PANEL KIRI =================
    PW, RW = hud_metrics(w)
    x, y = 14, 14
    ph = h - 28
    panel(frame, x, y, PW, ph)
    ix = x + 14
    iw = PW - 28

    put(frame, "SYSTEM STATUS", (ix, y + 27), CYAN, 0.5, 1, FONT_B)
    cv2.circle(frame, (x + PW - 20, y + 21), 4, GREEN if blink else shade(GREEN, 0.3), -1, cv2.LINE_AA)

    # --- FPS ---
    cy = y + 58
    section(frame, ix, cy, iw, "CAMERA FPS")
    fps_txt = f"{hud['fps']:.1f}"
    put(frame, fps_txt, (ix, cy + 38), ICE, 0.95, 1, FONT_B)
    put(frame, "FPS", (ix + text_width(fps_txt, 0.95, FONT_B) + 8, cy + 38), (160, 130, 80), 0.4)
    draw_sparkline(frame, ix, cy + 50, iw, 30, hud["fps_hist"], 40.0)

    # --- HANDS ---
    cy += 104
    section(frame, ix, cy, iw, "HANDS DETECTED")
    put(frame, str(hud["hands"]), (ix, cy + 36), ICE, 1.0, 1, FONT_B)
    for i in range(2):
        bx = ix + iw - 62 + i * 32
        if i < hud["hands"]:
            cv2.rectangle(frame, (bx, cy + 16), (bx + 26, cy + 34), shade(CYAN, 0.45), -1)
            cv2.rectangle(frame, (bx, cy + 16), (bx + 26, cy + 34), CYAN, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (bx, cy + 16), (bx + 26, cy + 34), shade(BLUE, 0.4), 1, cv2.LINE_AA)

    # --- TRACKING ---
    cy += 62
    section(frame, ix, cy, iw, "TRACKING STATUS")
    locked = hud["hands"] > 0
    st_color = GREEN if locked else AMBER
    dot = st_color if (locked or blink) else shade(st_color, 0.25)
    cv2.circle(frame, (ix + 5, cy + 26), 5, dot, -1, cv2.LINE_AA)
    put(frame, "LOCKED" if locked else "SEARCHING", (ix + 18, cy + 31), st_color, 0.5, 1, FONT_B)
    put(frame, "CONF", (ix, cy + 52), (160, 130, 80), 0.34)
    bar_x, bar_w = ix + 38, iw - 78
    cv2.rectangle(frame, (bar_x, cy + 44), (bar_x + bar_w, cy + 53), shade(BLUE, 0.45), 1)
    fill = int(bar_w * clamp(hud["conf"], 0, 1))
    if fill > 0:
        cv2.rectangle(frame, (bar_x + 1, cy + 45), (bar_x + fill, cy + 52), shade(CYAN, 0.85), -1)
    put(frame, f"{int(hud['conf'] * 100):3d}%", (bar_x + bar_w + 6, cy + 53), ICE, 0.36)

    # --- GESTURE ---
    cy += 76
    section(frame, ix, cy, iw, "GESTURE")
    g_color = GESTURE_COLORS.get(hud["gesture"], ICE)
    put(frame, hud["gesture"], (ix, cy + 31), g_color, 0.58, 1, FONT_B)
    sweep = int((t * 90) % iw)
    cv2.line(frame, (ix, cy + 42), (ix + iw, cy + 42), shade(g_color, 0.25), 1)
    cv2.line(frame, (ix + max(0, sweep - 24), cy + 42), (ix + sweep, cy + 42), g_color, 2, cv2.LINE_AA)

    # --- PORTAL ---
    cy += 62
    section(frame, ix, cy, iw, "PORTAL CORE")
    row(frame, ix, cy + 26, iw, "STATE", "ONLINE" if hud["active"] else "STANDBY",
        GREEN if hud["active"] else (150, 120, 70))
    row(frame, ix, cy + 46, iw, "SIZE", f"{hud['size']} PX", ICE)
    row(frame, ix, cy + 66, iw, "MODE", hud["mode"], MODE_COLORS.get(hud["mode"], CYAN))

    # footer
    put(frame, f"CAM {w}x{h}", (ix, y + ph - 14), (130, 105, 60), 0.32)

    # ================= PANEL KANAN (gauge ukuran) =================
    rx = w - 14 - RW
    panel(frame, rx, y, RW, ph)
    put(frame, "SCALE", (rx + 10, y + 26), CYAN, 0.38)
    cv2.line(frame, (rx + 8, y + 33), (rx + RW - 8, y + 33), shade(BLUE, 0.5), 1)

    gy0, gy1 = y + 48, y + ph - 70
    gx = rx + 24
    ratio = clamp((hud["size"] - MIN_SIZE) / (MAX_SIZE - MIN_SIZE), 0.0, 1.0)
    if not hud["active"]:
        ratio = 0.0
    cv2.rectangle(frame, (gx, gy0), (gx + 14, gy1), shade(BLUE, 0.5), 1)
    fill_h = int((gy1 - gy0 - 4) * ratio)
    if fill_h > 0:
        for yy in range(fill_h):
            k = yy / max(1, gy1 - gy0 - 4)
            cv2.line(frame, (gx + 2, gy1 - 2 - yy), (gx + 12, gy1 - 2 - yy),
                     mix(CYAN, PINK, k), 1)
    for i in range(11):
        ty = int(gy1 - (gy1 - gy0) * i / 10)
        ln = 8 if i % 5 == 0 else 4
        cv2.line(frame, (gx - ln, ty), (gx - 2, ty), shade(CYAN, 0.7), 1)
    if hud["active"]:
        my = int(gy1 - (gy1 - gy0) * ratio)
        tri = np.array([[gx + 18, my], [gx + 27, my - 5], [gx + 27, my + 5]], dtype=np.int32)
        cv2.fillPoly(frame, [tri], AMBER, cv2.LINE_AA)
    put(frame, "+", (rx + 10, gy0 + 8), GREEN, 0.5)
    put(frame, "-", (rx + 11, gy1 - 2), AMBER, 0.5)
    put(frame, f"{hud['size']}", (rx + 10, y + ph - 40), ICE, 0.5, 1, FONT_B)
    put(frame, "PX", (rx + 10, y + ph - 22), (160, 130, 80), 0.36)

    # ================= TENGAH (judul & petunjuk) =================
    left_end = x + PW
    mid = (left_end + rx) // 2
    avail = rx - left_end - 24

    title = "HOLOGRAPHIC PORTAL"
    tw = text_width(title, 0.7, FONT_B, 2)
    put(frame, title, (mid - tw // 2, 38), CYAN, 0.7, 2, FONT_B)
    sub = "NEURAL GESTURE INTERFACE  //  V2.0"
    sw = text_width(sub, 0.36)
    put(frame, sub, (mid - sw // 2, 58), shade(ICE, 0.8), 0.36)
    lx1, lx2 = mid - tw // 2 - 26, mid + tw // 2 + 26
    for (a, b) in ((lx1, mid - tw // 2 - 8), (mid + tw // 2 + 8, lx2)):
        cv2.line(frame, (a, 30), (b, 30), shade(CYAN, 0.7), 1, cv2.LINE_AA)

    hint = "SPREAD: ENLARGE | PINCH: SHRINK | FIST: CLOSE | F: FULLSCREEN | Q: EXIT"
    sc = 0.4
    while text_width(hint, sc) > avail and sc > 0.24:
        sc -= 0.02
    put(frame, hint, (mid - text_width(hint, sc) // 2, h - 20), (170, 140, 90), sc)


# =====================================================
# SUARA ROBOT
# =====================================================

class VoiceAnnouncer:
    """Mengubah kejadian (tangan muncul, portal on/off, gesture) menjadi ucapan.

    Dibuat anti-spam: gesture harus stabil dulu (VOICE_HOLD_SECONDS) dan kalimat
    yang sama punya cooldown, sehingga suara tidak ikut berkedip saat tangan
    bergerak dan deteksi gesture sesaat berubah-ubah.
    """

    HAND_LOST_SECONDS = 1.0   # tangan hilang < 1 dtk lalu muncul lagi tidak diucapkan ulang

    GESTURE_LINES = {
        "PINCH": "Portal control enabled.",
        "POINT": "Target selected.",
        "TWO HAND CONTROL": "Dual hand control enabled.",
    }

    def __init__(self, speaker):
        self.speaker = speaker
        self.prev_active = False
        self.candidate = None
        self.candidate_since = 0.0
        self.spoken_gesture = None
        self.last_said = {}
        self.hand_visible = False
        self.hand_lost_at = None

    def _say(self, text, now):
        if self.speaker is None:
            return
        if now - self.last_said.get(text, -1e9) < VOICE_COOLDOWN:
            return
        self.last_said[text] = now
        self.speaker.speak(text)

    def update(self, gesture, active, hand_count, now):
        # 1) tangan baru muncul
        if hand_count > 0:
            if not self.hand_visible:
                if self.hand_lost_at is None or now - self.hand_lost_at >= self.HAND_LOST_SECONDS:
                    self._say("Hand detected.", now)
            self.hand_visible = True
            self.hand_lost_at = None
        elif self.hand_visible:
            self.hand_visible = False
            self.hand_lost_at = now

        # 2) portal benar-benar menyala / mati (FIST & DOUBLE FIST lewat sini)
        if active != self.prev_active:
            self.prev_active = active
            self._say("System activated." if active else "System deactivated.", now)

        # 3) gesture yang sudah stabil
        if gesture != self.candidate:
            self.candidate = gesture
            self.candidate_since = now
        elif gesture != self.spoken_gesture and now - self.candidate_since >= VOICE_HOLD_SECONDS:
            self.spoken_gesture = gesture
            line = self.GESTURE_LINES.get(gesture)
            if line:
                self._say(line, now)


# =====================================================
# ENGINE (menyatukan semua efek)
# =====================================================

class HoloEngine:
    def __init__(self):
        self.scene = Scene()
        self.ps = PortalState()
        self.sparks = SparkSystem()
        self.portal_particles = PortalParticles()
        self.aura = HandAura()
        self.trails = {}
        self.fps_hist = deque(maxlen=90)
        self.fps = 0.0
        self.prev_t = None
        self.gesture_text = "NO HAND"

    def step(self, frame, hands, t):
        h, w = frame.shape[:2]
        self.scene.ensure(w, h)
        ps = self.ps

        # --- FPS ---
        if self.prev_t is not None:
            dt = t - self.prev_t
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0.0 else self.fps * 0.9 + inst * 0.1
        self.prev_t = t
        self.fps_hist.append(self.fps)

        # --- logika interaksi ---
        was_active = ps.active
        gesture_text = ps.update(hands, w, h)
        self.gesture_text = gesture_text
        if ps.active != was_active:
            self.sparks.burst(ps.center[0], ps.center[1])

        # --- layer efek (additive) ---
        fx = np.zeros_like(frame)           # dunia: portal, partikel, latar
        fx_hand = np.zeros_like(frame) if hands else None   # tangan (di atas portal)
        labels = []
        PW, RW = hud_metrics(w)
        x_lo, x_hi = 14 + PW + 8, w - 14 - RW - 8

        self.scene.draw_pulses(fx, t)

        geo = draw_portal(fx, ps, t, labels)
        if geo is not None:
            prj, R, depth = geo
            self.portal_particles.draw(fx, prj, R, depth, t)
            # percikan tangensial dari tepi portal
            if random.random() < 0.75:
                a = random.uniform(0, math.tau)
                edge = prj.project(np.array([[R * math.cos(a), R * math.sin(a), 0.0]]))[0]
                self.sparks.emit(edge[0], edge[1], 1, speed=(0.4, 1.8), life=(16, 34),
                                 angle=a + math.pi / 2, spread=0.7)

        beam_color = MODE_COLORS.get(ps.mode, CYAN)
        if ps.mode == "STABLE" or ps.mode == "OFFLINE":
            beam_color = CYAN

        for i, hd in enumerate(hands):
            draw_hand(fx_hand, hd.pts, t)

            for tip in TIPS:
                dq = self.trails.setdefault((i, tip), deque(maxlen=9))
                dq.append(hd.pts[tip])
                draw_trail(fx_hand, dq, TIP_COLORS[tip])

            self.aura.draw(fx_hand, hd.center, hd.scale, t, i * 1.7)

            if random.random() < 0.7:
                tip = random.choice(TIPS)
                self.sparks.emit(hd.pts[tip][0], hd.pts[tip][1], 1,
                                 speed=(0.3, 1.6), life=(14, 30))

            bx, by = draw_bracket(fx_hand, hd.bbox, shade(CYAN, 0.85))
            txt = f"HAND {i + 1:02d} | {hd.gesture} | {int(hd.score * 100)}%"
            lx = clamp(bx, x_lo, max(x_lo, x_hi - text_width(txt, 0.36)))
            ly = clamp(by - 8, 84, h - 44)
            labels.append((txt, (lx, ly), ICE, 0.36))

        for key in [k for k in self.trails if k[0] >= len(hands)]:
            del self.trails[key]

        # garis kontrol ukuran portal
        if ps.active:
            if len(hands) == 1 and hands[0].gesture != "FIST":
                draw_beam(fx_hand, hands[0].pts[4], hands[0].pts[8], beam_color, t)
            elif len(hands) >= 2:
                draw_beam(fx_hand, hands[0].pts[8], hands[1].pts[8], beam_color, t)

        self.sparks.update_draw(fx)
        self.scene.draw_scan(fx, t)

        out = compose(frame, self.scene, fx, fx_hand)

        for text, pos, color, scale in labels:
            put(out, text, pos, color, scale)

        conf = (sum(hd.score for hd in hands) / len(hands)) if hands else 0.0
        hud = {
            "fps": self.fps,
            "fps_hist": self.fps_hist,
            "hands": len(hands),
            "conf": conf,
            "gesture": gesture_text,
            "active": ps.active,
            "size": int(ps.size),
            "mode": ps.mode,
        }
        draw_hud(out, hud, t)
        return out


# =====================================================
# MAIN
# =====================================================

def main():
    if not os.path.exists(MODEL):
        raise FileNotFoundError("hand_landmarker.task tidak ditemukan!")

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )
    landmarker = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        landmarker.close()
        raise RuntimeError("Kamera tidak ditemukan!")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    speaker = None
    if VOICE_ENABLED and RobotVoice is not None:
        try:
            speaker = RobotVoice()
        except Exception as error:
            print("[Voice] Gagal dimulai:", error)
    voice = VoiceAnnouncer(speaker)

    engine = HoloEngine()
    fullscreen = False
    last_timestamp = -1
    t0 = time.perf_counter()

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
            last_timestamp = timestamp

            results = landmarker.detect_for_video(mp_image, timestamp)
            hands = extract_hands(results, w, h)

            now = time.perf_counter() - t0
            out = engine.step(frame, hands, now)
            voice.update(engine.gesture_text, engine.ps.active, len(hands), now)
            cv2.imshow(WINDOW, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )

    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        if speaker is not None:
            speaker.close()
        print("HOLOGRAPHIC PORTAL SYSTEM CLOSED")


if __name__ == "__main__":
    main()