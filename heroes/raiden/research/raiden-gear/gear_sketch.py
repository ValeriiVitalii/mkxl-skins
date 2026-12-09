"""Эскизы наборов экипировки турнирного Рейдена поверх снимка из игры. Только картинки: в игру отсюда ничего не идёт.

Запуск: ../../../../.venv/bin/python gear_sketch.py  ->  img/set1_sheet.jpg, img/set2_sheet.jpg
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, 'img')
SHOT = os.path.join(IMG, 'shot_left.png')  # левый Рейден со снимка пользователя (Тренировочная арена)
S = 3  # суперсэмплинг ради сглаженных краёв
TILE = 330

NAVY = dict(light=(78, 92, 124), base=(36, 44, 64), dark=(12, 15, 24))
NAVY_HI = dict(light=(96, 112, 148), base=(46, 56, 80), dark=(16, 20, 30))
STRAW = dict(light=(222, 205, 142), base=(176, 156, 96), dark=(96, 82, 46))
STRAW_CORE = dict(light=(90, 76, 40), base=(62, 52, 26), dark=(36, 30, 14))
PAPER = dict(light=(246, 246, 240), base=(222, 223, 218), dark=(150, 152, 156))
BRONZE = dict(light=(236, 196, 120), base=(168, 124, 58), dark=(70, 48, 22))
INK = dict(light=(60, 40, 18), base=(45, 30, 12), dark=(25, 16, 6))
WOOD = dict(light=(168, 118, 78), base=(92, 58, 36), dark=(28, 16, 9))
BONE = dict(light=(244, 236, 210), base=(204, 192, 154), dark=(108, 96, 68))


class Layer:
    """Слой рисунка в координатах снимка; k и off переносят те же координаты на плитку предмета."""

    def __init__(self, w, h, k=1.0, off=(0.0, 0.0), seed=7):
        self.w, self.h, self.k, self.off = w, h, k, off
        self.rgb = np.zeros((h * S, w * S, 3), 'f4')
        self.a = np.zeros((h * S, w * S), 'f4')
        self.rng = np.random.default_rng(seed)

    def _sc(self, pts):
        return [((x * self.k + self.off[0]) * S, (y * self.k + self.off[1]) * S) for x, y in pts]

    def _mask(self, pts, pad, draw):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, y0 = max(int(min(xs) - pad), 0), max(int(min(ys) - pad), 0)
        x1, y1 = min(int(max(xs) + pad) + 1, self.w * S), min(int(max(ys) + pad) + 1, self.h * S)
        if x1 <= x0 or y1 <= y0:
            return None
        m = Image.new('L', (x1 - x0, y1 - y0), 0)
        draw(ImageDraw.Draw(m), [(x - x0, y - y0) for x, y in pts])
        mask = np.asarray(m, 'f4') / 255
        return (mask, x0, y0, x1, y1) if mask.any() else None

    def _put(self, col, k, x0, y0, x1, y1):
        sub = self.rgb[y0:y1, x0:x1]
        sub[:] = sub * (1 - k[..., None]) + col * k[..., None]
        self.a[y0:y1, x0:x1] = np.maximum(self.a[y0:y1, x0:x1], k)

    def shaded(self, pts, mat, direction=(0.3, 1.0), noise=10, edge=True, alpha=1.0, cyl=False):
        got = self._mask(self._sc(pts), 2, lambda d, p: d.polygon(p, fill=255))
        if got is None:
            return
        mask, x0, y0, x1, y1 = got
        yy, xx = np.mgrid[y0:y1, x0:x1].astype('f4')
        d = np.array(direction, 'f4') / np.linalg.norm(direction)
        t = xx * d[0] + yy * d[1]
        t = (t - t[mask > 0].min()) / max(np.ptp(t[mask > 0]), 1)
        if cyl:
            t = np.clip(np.abs(t - 0.3) / 0.7, 0, 1)
        lo, mid, hi = (np.array(mat[n], 'f4') for n in ('light', 'base', 'dark'))
        t = t[..., None]
        col = np.where(t < 0.45, lo + (mid - lo) * (t / 0.45), mid + (hi - mid) * ((t - 0.45) / 0.55))
        col = col + self.rng.normal(0, noise, col.shape[:2])[..., None]
        if edge:
            size = max(int(1.5 * S * self.k) // 2 * 2 + 1, 3)
            er = np.asarray(Image.fromarray((mask * 255).astype('u1')).filter(ImageFilter.MinFilter(size)), 'f4') / 255
            rim = np.clip(mask - er, 0, 1)[..., None] * 0.55
            col = col * (1 - rim) + hi * rim
        self._put(col, mask * alpha, x0, y0, x1, y1)

    def line(self, pts, color, width, alpha=1.0):
        w = max(int(round(width * S * self.k)), 1)
        got = self._mask(self._sc(pts), w + 2, lambda d, p: d.line(p, fill=255, width=w, joint='curve'))
        if got is None:
            return
        mask, x0, y0, x1, y1 = got
        self._put(np.array(color, 'f4'), mask * alpha, x0, y0, x1, y1)

    def compose(self, img, shadow=0.45, offset=(3, 5)):
        big = np.asarray(img.resize((self.w * S, self.h * S), Image.BICUBIC), 'f4')
        sh = Image.fromarray((self.a * 255).astype('u1')).filter(ImageFilter.GaussianBlur(4 * S * self.k))
        dx, dy = int(offset[0] * S * self.k), int(offset[1] * S * self.k)
        sh = np.roll(np.roll(np.asarray(sh, 'f4') / 255, dy, 0), dx, 1) * shadow
        big = big * (1 - sh[..., None])
        big = big * (1 - self.a[..., None]) + np.clip(self.rgb, 0, 255) * self.a[..., None]
        return Image.fromarray(np.clip(big, 0, 255).astype('u1')).resize((self.w, self.h), Image.LANCZOS)


def resample(pts, step=None, n=None):
    pts = np.array(pts, 'f4')
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    at = np.arange(0, s[-1], step) if n is None else np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])], 1)


def lerp_lines(a, b, t):
    return [(ax + (bx - ax) * t, ay + (by - ay) * t) for (ax, ay), (bx, by) in zip(a, b)]


def circle(c, rx, ry=None, n=30):
    ry = rx if ry is None else ry
    return [(c[0] + rx * np.cos(q), c[1] + ry * np.sin(q)) for q in np.linspace(0, 2 * np.pi, n, endpoint=False)]


def rope(L, centre, thick, step=7.5, tilt=0.95, taper_ends=True):
    c = resample(centre, step=step * thick / 33)
    if len(c) < 2:
        return
    nrm = []
    for i in range(len(c)):
        t = c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)]
        t /= np.linalg.norm(t)
        nrm.append(np.array([t[1], -t[0]]))
    tp = (lambda i: 0.78 + 0.22 * np.sin(np.pi * i / (len(c) - 1))) if taper_ends else (lambda i: 1.0)
    core = [tuple(c[i] + nrm[i] * thick * 0.42 * tp(i)) for i in range(len(c))]
    core += [tuple(c[i] - nrm[i] * thick * 0.42 * tp(i)) for i in range(len(c))][::-1]
    L.shaded(core, STRAW_CORE, direction=(0, 1), noise=4, edge=False)
    for i in range(len(c)):
        n = nrm[i]
        t = np.array([-n[1], n[0]])
        u = np.cos(tilt) * t + np.sin(tilt) * n
        v = np.array([u[1], -u[0]])
        a, b = thick * 0.6 * tp(i), thick * 0.21 * tp(i)
        L.shaded([tuple(c[i] + a * np.cos(q) * u + b * np.sin(q) * v) for q in np.linspace(0, 2 * np.pi, 24)], STRAW, direction=tuple(n), noise=12)


def taper_stroke(L, pts, w0, w1, mat, direction=(0.4, 1)):
    c = resample(pts, n=24)
    left, right = [], []
    for i in range(len(c)):
        t = c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)]
        t /= np.linalg.norm(t)
        n = np.array([t[1], -t[0]])
        w = (w0 + (w1 - w0) * i / (len(c) - 1)) / 2
        left.append(tuple(c[i] + n * w))
        right.append(tuple(c[i] - n * w))
    L.shaded(left + right[::-1], mat, direction=direction, noise=6)


def thatch(L, top, bottom, tiers=2, n=28, seed=3):
    """Соломенная кровля ярусами: верхний ярус перекрывает нижний, нижняя кромка каждого — рваная."""
    rng = np.random.default_rng(seed)
    T, B = resample(top, n=n), resample(bottom, n=n)
    down = B[n // 2] - T[n // 2]
    for tier in reversed(range(tiers)):
        t0, t1 = tier / tiers, (tier + 1) / tiers
        upper = lerp_lines(T, B, max(t0 - 0.04, 0))
        lower = [tuple(T[j] + (B[j] - T[j]) * (t1 + (0.07 if j % 2 else -0.02) / tiers * 2)) for j in range(n)]
        L.shaded(upper + lower[::-1], STRAW, direction=tuple(down), noise=14)
        for _ in range(n * 5):
            s = rng.uniform(0, n - 1.001)
            j, f = int(s), s - int(s)
            a, b = T[j] + (T[j + 1] - T[j]) * f, B[j] + (B[j + 1] - B[j]) * f
            u0 = rng.uniform(t0, t1 - 0.25 / tiers)
            u1 = min(u0 + rng.uniform(0.25, 0.6) / tiers, t1 + 0.04 / tiers)
            tone = rng.uniform(0, 1)
            col = tuple(np.array(STRAW['dark']) * (1 - tone) + np.array(STRAW['light']) * tone)
            L.line([tuple(a + (b - a) * u0), tuple(a + (b - a) * u1)], col, 0.9, alpha=0.7)
        L.line(lerp_lines(T, B, t1 - 0.02 / tiers), STRAW['dark'], 0.8, alpha=0.35)


def tomoe(L, c, rx, ry=None):
    ry = rx if ry is None else ry
    L.shaded(circle(c, rx, ry), BRONZE, direction=(0.4, 1), noise=6)
    L.line(circle(c, rx * 0.82, ry * 0.82) + [circle(c, rx * 0.82, ry * 0.82)[0]], BRONZE['dark'], max(rx * 0.06, 0.8))
    for a in (0.3, 0.3 + 2.094, 0.3 + 4.189):
        head = (c[0] + 0.36 * rx * np.cos(a), c[1] + 0.36 * ry * np.sin(a))
        L.shaded(circle(head, rx * 0.24, ry * 0.24, 16), INK, edge=False, noise=2)
        tail = [(c[0] + r * rx * np.cos(a + q), c[1] + r * ry * np.sin(a + q)) for q, r in zip(np.linspace(0.2, 1.7, 8), np.linspace(0.5, 0.7, 8))]
        L.line(tail, INK['base'], rx * 0.13)


def bolt_mark(L, mid, d, n, k=1.0):
    bolt = [(-2.5, -6), (2.5, -6), (0.5, -1), (4, -1), (-2.5, 7), (-0.5, 1.5), (-4, 1.5)]
    L.shaded([tuple(np.array(mid) - x * k * d - y * k * n) for x, y in bolt], INK, edge=False, noise=2)


# --- Набор 1: «Страж грозы» -------------------------------------------------------------------

PAD_L = ([(266, 206), (232, 210), (196, 220), (160, 236)], [(268, 264), (238, 268), (203, 274), (168, 285)])
PAD_R = ([(466, 231), (505, 241), (541, 262), (573, 296), (597, 330)], [(466, 278), (494, 289), (523, 309), (552, 338), (580, 362)])
ARM_L = ([(86, 285), (156, 293), (165, 306), (160, 338), (118, 349), (90, 345), (80, 316)], (92, 318), (158, 320),
         [[(88, 287), (80, 316), (90, 345)], [(157, 294), (165, 306), (160, 337)]])
ARM_R = ([(624, 360), (660, 349), (689, 343), (696, 362), (679, 382), (661, 405), (641, 420), (626, 412), (620, 386)], (628, 400), (688, 356),
         [[(689, 344), (696, 362), (680, 381)], [(624, 360), (620, 386), (626, 412)]])
SHIN_L = ((191, 864), (192, 996), 42)
SHIN_R = ((567, 842), (604, 948), 41)
BELT = [(255, 456), (320, 455), (385, 460), (445, 472), (505, 492)]


def lamellar_pad(L, top, bottom, rows=3):
    tb = np.array(bottom[len(bottom) // 2], 'f4') - np.array(top[len(top) // 2], 'f4')
    L.shaded(top + bottom[::-1], NAVY, direction=tuple(tb), noise=7, cyl=True)
    for r in range(1, rows):
        ln = lerp_lines(top, bottom, r / rows)
        L.line(ln, NAVY['dark'], 2.2)
        L.line([(x, y + 1.6) for x, y in ln], (95, 110, 145), 0.9, alpha=0.8)
        for p in resample(ln, step=9)[1::2]:
            L.line([(p[0] - 1.5, p[1] - 3.5), (p[0] + 1.5, p[1] + 3.5)], STRAW['light'], 1.6)
    L.line(bottom, STRAW['base'], 3.2)
    L.line([(x, y - 1) for x, y in bottom], STRAW['light'], 1.1, alpha=0.9)
    L.line(top, (100, 116, 150), 1.4, alpha=0.9)


def bracer(L, poly, axis_a, axis_b, cuffs):
    a, b = np.array(axis_a, 'f4'), np.array(axis_b, 'f4')
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    L.shaded(poly, NAVY, direction=tuple(n), noise=8, cyl=True)
    for c in cuffs:
        L.line(c, STRAW['base'], 3.4)
        L.line(c, STRAW['light'], 1.2, alpha=0.8)
    L.line([tuple(a), tuple(b)], NAVY['dark'], 2.0)
    L.line([tuple(a + (b - a) * i / 9 + n * (5 if i % 2 else -5)) for i in range(10)], STRAW['light'], 1.6)
    mid = a + (b - a) * 0.5
    L.shaded([tuple(mid + 8.5 * np.cos(q) * d + 8.5 * np.sin(q) * n) for q in np.linspace(0, 2 * np.pi, 24)], BRONZE, direction=(0.4, 1), noise=6)
    bolt_mark(L, mid, d, n)


def shin_guard(L, top_c, bot_c, half_w):
    a, b = np.array(top_c, 'f4'), np.array(bot_c, 'f4')
    ln = np.linalg.norm(b - a)
    d = (b - a) / ln
    n = np.array([d[1], -d[0]])
    P = lambda u, v: tuple(a + n * u + d * v)
    edges = [-half_w, -half_w * 0.42, half_w * 0.42, half_w]
    for (u0, u1), mat in zip(zip(edges[:-1], edges[1:]), (NAVY, NAVY_HI, NAVY)):
        g = 1.4
        L.shaded([P(u0 + g, 4), P(u1 - g, 4), P(u1 - g, ln - 10), P((u0 + u1) / 2, ln - 2), P(u0 + g, ln - 10)], mat, direction=tuple(n), noise=7, cyl=True)
        L.line([P(u0 + g + 2, 8), P(u0 + g + 2, ln - 14)], (110, 126, 160), 1.0, alpha=0.6)
    for v in (ln * 0.22, ln * 0.72):
        L.line([P(-half_w - 3, v), P(half_w + 3, v)], STRAW['base'], 3.6)
        L.line([P(-half_w - 3, v - 1), P(half_w + 3, v - 1)], STRAW['light'], 1.2, alpha=0.8)
        L.shaded([P(half_w * 0.1 - 4, v - 4), P(half_w * 0.1 + 4, v - 4), P(half_w * 0.1 + 5, v + 5), P(half_w * 0.1 - 5, v + 5)], STRAW, noise=8)


def shide(L, x0, y0, w=17, h=31, n=4, flip=1):
    x, y = x0, y0
    for i in range(n):
        dx = (w * 0.9) * (1 if (i % 2 == 0) == (flip > 0) else -1)
        L.shaded([(x, y), (x + w, y), (x + w + dx, y + h), (x + dx, y + h)], PAPER, direction=(1, 0.3), noise=5)
        x, y = x + dx, y + h - 2


def s1_pads(L):
    lamellar_pad(L, *PAD_L)
    lamellar_pad(L, *PAD_R)


def s1_bracers(L):
    bracer(L, *ARM_L)
    bracer(L, *ARM_R)


def s1_shins(L):
    shin_guard(L, *SHIN_L)
    shin_guard(L, *SHIN_R)


def s1_belt(L):
    shide(L, 330, 474, flip=1)
    shide(L, 405, 480, flip=-1)
    rope(L, BELT, 33)


def s1_crest(L):
    bolt = [(436, 30), (466, 30), (452, 60), (472, 60), (432, 112), (444, 72), (424, 72)]
    L.shaded(bolt, BRONZE, direction=(1, 0.4), noise=7)
    L.line([(438, 32), (463, 32), (450, 60), (470, 61)], BRONZE['light'], 1.3, alpha=0.9)
    L.shaded(circle((447, 101), 15, 10), BRONZE, direction=(0.3, 1), noise=6)
    ring = circle((447, 101), 9, 6, 24)
    L.line(ring + [ring[0]], BRONZE['dark'], 1.4)


def s1_ofuda(L):
    for x, y, ln in ((270, 136, 44), (292, 132, 56), (314, 128, 48)):
        L.shaded([(x - 5, y), (x + 5, y + 1), (x + 6, y + ln), (x - 4, y + ln - 1)], PAPER, direction=(0.3, 1), noise=4)
        for i in range(3):
            yy = y + 9 + i * (ln - 16) / 3
            L.line([(x - 1.5, yy), (x + 2.5, yy + 1.5), (x - 0.5, yy + 5)], (150, 30, 28), 1.3)


# --- Набор 2: «Странник в грозу» --------------------------------------------------------------

MINO_L = ([(296, 203), (262, 204), (230, 209), (196, 219), (152, 238)], [(292, 304), (252, 300), (215, 294), (180, 284), (142, 268)])
MINO_R = ([(450, 222), (470, 231), (505, 241), (541, 262), (573, 296), (602, 334)], [(446, 300), (466, 304), (496, 314), (526, 330), (556, 352), (584, 374)])
BEADS = [(300, 216), (306, 262), (318, 306), (340, 344), (372, 366), (404, 350), (426, 310), (440, 266), (448, 230)]


def s2_mino(L):
    thatch(L, *MINO_L, seed=3)
    thatch(L, *MINO_R, seed=5)
    for top in (MINO_L[0], MINO_R[0]):
        rope(L, [(x, y + 3) for x, y in top], 8, taper_ends=False)


def s2_beads(L):
    pts = resample(BEADS, step=17.5)
    for i, p in enumerate(pts):
        big = i == len(pts) // 2
        L.shaded(circle(tuple(p), 10.5 if big else 8.2, n=22), BRONZE if big else WOOD, direction=(0.5, 1), noise=5)
        L.line([(p[0] - 3, p[1] - 4), (p[0] - 1, p[1] - 5)], (250, 235, 215), 1.4, alpha=0.7)
    low = pts[len(pts) // 2]
    for dx in (-4, 0, 4):
        L.line([(low[0] + dx * 0.4, low[1] + 10), (low[0] + dx, low[1] + 46)], NAVY['light'] if dx else NAVY['base'], 3.2)
    L.line([(low[0] - 5, low[1] + 15), (low[0] + 5, low[1] + 15)], STRAW['light'], 2.4)


def rope_cuff(L, axis_a, axis_b, half_w, coils=5):
    a, b = np.array(axis_a, 'f4'), np.array(axis_b, 'f4')
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    for i in range(coils):
        p = a + (b - a) * (i + 0.5) / coils
        rope(L, [tuple(p - n * half_w + d * 2), tuple(p - d * 2), tuple(p + n * half_w + d * 2)], 11, taper_ends=False)


def s2_cuffs(L):
    rope_cuff(L, (90, 318), (160, 320), 31)
    rope_cuff(L, (626, 402), (690, 356), 30)


def gaiter(L, top_c, bot_c, half_w, seed):
    a, b = np.array(top_c, 'f4'), np.array(bot_c, 'f4')
    ln = np.linalg.norm(b - a)
    d = (b - a) / ln
    n = np.array([d[1], -d[0]])
    P = lambda u, v: tuple(a + n * u + d * v)
    thatch(L, [P(-half_w, 0), P(0, -2), P(half_w, 0)], [P(-half_w + 2, ln), P(0, ln + 3), P(half_w - 2, ln)], tiers=2, n=18, seed=seed)
    for v in (ln * 0.12, ln * 0.6):
        rope(L, [P(-half_w - 2, v), P(0, v + 3), P(half_w + 2, v)], 9, taper_ends=False)


def s2_gaiters(L):
    gaiter(L, (191, 862), (192, 994), 44, 11)
    gaiter(L, (567, 840), (603, 946), 43, 13)


def s2_horns(L):
    for sgn, tip in ((1, (514, 22)), (-1, (392, 26))):
        base = (447 + 6 * sgn, 100)
        mid1, mid2 = (447 + 30 * sgn, 84), (447 + 44 * sgn + (4 if sgn > 0 else -2), 52)
        taper_stroke(L, [base, mid1, mid2, tip], 11, 2.5, BONE)
        taper_stroke(L, [mid1, (mid1[0] + 16 * sgn, mid1[1] - 2), (mid1[0] + 26 * sgn, mid1[1] - 18)], 6, 1.5, BONE)
    tomoe(L, (447, 100), 14, 10)


def s2_drum(L):
    for x in (340, 384):
        L.line([(x, 478), (x - 3, 532)], NAVY['base'], 7)
        L.line([(x - 1.5, 480), (x - 4.5, 530)], NAVY['light'], 1.6, alpha=0.7)
        L.line([(x - 6, 500), (x + 3, 500)], STRAW['light'], 3)
        for dx in (-5, -2, 1, 4):
            L.line([(x - 3 + dx * 0.5, 532), (x - 3 + dx, 556)], NAVY['light'] if dx % 2 else NAVY['base'], 1.8)
    tomoe(L, (362, 459), 27, 25)


SETS = {
    'set1': ('Набор 1 — «Страж грозы»', [
        ('Наплечники-пластины', 'лепка плеч рубахи + краска', s1_pads, (455, 220, 607, 372)),
        ('Наручи', 'лепка обмоток + краска', s1_bracers, (606, 334, 710, 432)),
        ('Поножи', 'лепка обмоток + краска', s1_shins, (138, 852, 246, 1006)),
        ('Жгут и бумажные молнии', 'лепка пояса + ~80 новых вершин', s1_belt, (246, 432, 516, 606)),
        ('Гребень-молния', '~120 новых вершин в шляпе', s1_crest, (410, 20, 486, 118)),
        ('Талисманы офуда', '~70 новых вершин в шляпе', s1_ofuda, (256, 126, 330, 194)),
    ]),
    'set2': ('Набор 2 — «Странник в грозу»', [
        ('Соломенная накидка', 'лепка плеч рубахи + краска', s2_mino, (436, 212, 612, 384)),
        ('Чётки с кистью', '~250 новых вершин на груди', s2_beads, (288, 204, 460, 420)),
        ('Обмотки-жгуты', 'лепка обмоток + краска', s2_cuffs, (606, 334, 710, 432)),
        ('Соломенные гетры', 'лепка обмоток + краска', s2_gaiters, (136, 850, 248, 1008)),
        ('Рога с костюма «Тьма»', '238 вершин, готовая деталь игры', s2_horns, (384, 14, 522, 116)),
        ('Бляха-барабан с кистями', 'лепка пояса + краска', s2_drum, (318, 428, 408, 562)),
    ]),
}
MARKS = {
    'set1': [(1, (241, 212)), (1, (556, 254)), (2, (146, 292)), (2, (681, 357)), (3, (96, 930)), (3, (650, 875)), (4, (326, 446)), (5, (506, 34)), (6, (226, 134))],
    'set2': [(1, (176, 200)), (1, (586, 262)), (2, (470, 300)), (3, (126, 272)), (3, (716, 396)), (4, (96, 930)), (4, (656, 880)), (5, (540, 40)), (6, (300, 440))],
}


def font(size, bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial%s.ttf' % (' Bold' if bold else ''), size)


def wearing(items, src):
    L = Layer(*src.size)
    for _, _, fn, _ in items:
        fn(L)
    return L.compose(src)


def tile(index, title, note, fn, box):
    k = (TILE - 110) / max(box[2] - box[0], box[3] - box[1])
    off = (TILE / 2 - (box[0] + box[2]) / 2 * k, TILE / 2 + 8 - (box[1] + box[3]) / 2 * k)
    L = Layer(TILE, TILE, k, off)
    fn(L)
    im = L.compose(Image.new('RGB', (TILE, TILE), (24, 26, 32)), shadow=0.6)
    d = ImageDraw.Draw(im)
    d.text((10, 8), f'{index}  {title}', font=font(19, True), fill=(255, 255, 255))
    d.text((10, TILE - 30), note, font=font(17), fill=(220, 220, 140))
    return im


def sheet(key):
    name, items = SETS[key]
    src = Image.open(SHOT).convert('RGB')
    worn = wearing(items, src)
    worn.save(os.path.join(IMG, f'{key}_worn.png'))
    W, H = src.size
    width = TILE * len(items)
    out = Image.new('RGB', (width, 64 + TILE + 56 + H), (16, 18, 23))
    d = ImageDraw.Draw(out)
    d.text((16, 16), name, font=font(30, True), fill=(255, 255, 255))
    for i, (title, note, fn, box) in enumerate(items):
        out.paste(tile(i + 1, title, note, fn, box), (TILE * i, 64))
    x0 = (width - (2 * W + 20)) // 2
    y0 = 64 + TILE + 56
    d.text((x0 + 8, y0 - 42), 'Сейчас', font=font(26, True), fill=(255, 255, 255))
    d.text((x0 + W + 28, y0 - 42), 'С набором (набросок от руки)', font=font(26, True), fill=(255, 255, 255))
    out.paste(src, (x0, y0))
    out.paste(worn, (x0 + W + 20, y0))
    for n, (x, y) in MARKS[key]:
        X, Y = x0 + W + 20 + x, y0 + y
        d.ellipse((X - 15, Y - 15, X + 15, Y + 15), fill=(250, 200, 40), outline=(20, 20, 20), width=2)
        d.text((X - 6, Y - 13), str(n), font=font(22), fill=(20, 20, 20))
    path = os.path.join(IMG, f'{key}_sheet.jpg')
    out.save(path, quality=92)
    return path


if __name__ == '__main__':
    for key in SETS:
        print(sheet(key))
