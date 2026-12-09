"""Тест «Набора 1»: каменные пластины на предплечьях и кистях (по эскизу ideas_sketch.idea_arms).

На тыльной стороне каждого предплечья — три пластины внахлёст, как черепица, от локтя к кисти; на тыле кисти —
плита и бугры над костяшками. Это лепка вершин кожи (секции 2, 3): веса костей, развёртка и число вершин не
меняются. Сетка предплечья редкая (кольцо примерно из 16 вершин через 3–4 см), поэтому щель под кромкой и
светлая кромка нарисованы в текстуре по месту на модели (Diff), а в карте нормалей — канавка под кромкой.
Обе руки смотрят в одни и те же точки атласа (левая со сдвигом v на 1), краска считается по правой.
"""
import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from donor import world_bones          # первым: добавляет корень проекта в путь импорта
from druza_mesh import ATLAS_SECTIONS, _rows, dilate, erode, raster
from druza_paint import BLEED_PX, _bleed, rock_rect
from mkx_skelmesh import mesh_skeleton
from PIL import Image
from render import unpack_bones
from set1_belt import _decode, _encode, _place, _rotate, _unit
from slots import tangent_frames

HERE = os.path.dirname(os.path.abspath(__file__))
# нынешний «Набор 1 — По умолчанию» (Друза + пояс), только читать
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')

SKIN = (2, 3)
HEIGHT_SCALE = 1.0     # доля высот эскиза (план разрешает до ~0.6, если рука выйдет раздутой)
ARM_WEIGHT = 0.5       # вершина руки ниже локтя: суммарный вес костей предплечья, локтя, кисти и пальцев
MIN_LIFT = 0.02        # см: меньший сдвиг не делается
MOVED_EPS = 1e-4       # см: вершина основы, отошедшая от оригинала больше этого, уже чья-то (чешуя «Друзы»)
FORE_TIERS = [(0.03, 0.42, 150.0, 2.7), (0.36, 0.72, 150.0, 2.6), (0.66, 1.00, 150.0, 2.4)]
HAND_TIERS = [(0.02, 0.92, 80.0, 1.1)]
# ярус: начало и конец вдоль оси (доли длины), полуширина в градусах от тыла, высота у нижней кромки в см
FORE_CHEVRON, HAND_CHEVRON = 0.10, 0.0    # насколько середина пластины опущена к кисти относительно краёв (доли длины)
BASE_SHARE = 0.12      # доля высоты у верхнего края пластины, там она уходит под предыдущую
EDGE_FADE = 25.0       # градусов: на столько пластина сходит на нет к краю по углу
KNUCKLE_H, KNUCKLE_R, KNUCKLE_UP = 1.5, 1.5, 1.6    # бугор: высота, радиус, подъём центра над суставом, см
KNUCKLE_FACING = 0.1   # бугры только там, где нормаль смотрит в тыл кисти больше этого
FINGER_KEEP, FINGER_FADE = 0.5, 1.0       # см за суставом вдоль кисти: бугор полный, потом сходит на нет — пальцы не трогаются
FINGERS = ('Index', 'Middle', 'Ring', 'Pinky')
SHADOW_CM, SHADOW_DARK = 1.3, 0.8         # тень под кромкой: первые 1,3 см пластины темнее, у самой кромки на 80%
LIP_FROM, LIP_LIGHT = 0.90, 0.22          # светлая кромка: последние 10% длины пластины, +22%
# эскиз красил этот участок атласа дважды (за левую и за правую руку), поэтому линии в нём темнее: до −96% и +49%
GROOVE_W, GROOVE_D = 1.3, 0.4             # канавка под кромкой в карте нормалей: ширина и глубина, см


def _frame(a0, a1):
    axis = np.asarray(a1, 'f8') - np.asarray(a0, 'f8')
    length = np.linalg.norm(axis)
    axis = axis / length
    up = np.array([0, 0, 1.0]) - axis[2] * axis
    up /= np.linalg.norm(up)
    return axis, length, up, np.cross(axis, up)


def _coords(p, a0, a1):
    """Доля t вдоль оси a0 -> a1, угол от тыла (град), единичное направление от оси, длина оси."""
    axis, length, up, front = _frame(a0, a1)
    rel = np.asarray(p, 'f8') - np.asarray(a0, 'f8')
    t = rel @ axis / length
    radial = rel - np.outer(rel @ axis, axis)
    r = np.linalg.norm(radial, axis=1)
    theta = np.degrees(np.arctan2(radial @ front, radial @ up))
    return t, theta, radial / np.maximum(r, 1e-9)[:, None], length


def _tier(t, theta, tier, chevron, seen, length):
    """Место в пластине без обрезки по её границам: доля s от верхнего края к кромке, сколько см от линии seen
    (там пластина выходит из-под предыдущей) и спад к краю по углу."""
    t0, t1, half, _ = tier
    shift = chevron * (1 - np.clip(np.abs(theta) / half, 0, 1))
    s = (t - t0 - shift) / (t1 - t0)
    gap = (t - shift - seen) * length
    fade = np.clip((half - np.abs(theta)) / EDGE_FADE, 0, 1)
    return s, gap, fade


def field(p, a0, a1, tiers, chevron):
    """Пластины внахлёст на руке от a0 к a1 в точках p [n, 3] (по вершинам и по точкам текстуры).

    -> dir (направление сдвига — от оси наружу), height (см), s (0 у верхнего края, 1 у нижней кромки),
    gap (см от места, где пластина выходит из-под кромки предыдущей; у первой — от её начала),
    tier (номер видимой пластины, -1 вне пластин), fade (спад по углу)."""
    t, theta, direction, length = _coords(p, a0, a1)
    n = len(t)
    out = SimpleNamespace(dir=direction, height=np.zeros(n), s=np.zeros(n), gap=np.zeros(n),
                          tier=np.full(n, -1), fade=np.zeros(n))
    seen = None
    for k, tier in enumerate(tiers):
        t0, t1, half, h = tier
        s, gap, fade = _tier(t, theta, tier, chevron, t0 if seen is None else seen, length)
        inside = (s >= 0) & (s <= 1) & (np.abs(theta) < half)
        hk = np.where(inside, h * (BASE_SHARE + (1 - BASE_SHARE) * np.clip(s, 0, 1) ** 2) * fade, 0.0)
        over = hk > out.height
        out.height[over], out.s[over], out.gap[over], out.tier[over], out.fade[over] = hk[over], s[over], gap[over], k, fade[over]
        seen = t1
    return out


@dataclass
class Arm:
    side: int
    elbow: np.ndarray       # кость <..>ForeArm
    wrist: np.ndarray       # кость <..>Hand
    knuckles: np.ndarray    # [4, 3] суставы <..>Hand{Index,Middle,Ring,Pinky}1
    back: np.ndarray        # тыл кисти


def arm_from_bones(side, elbow, wrist, knuckles):
    knuckles = np.asarray(knuckles, 'f8')
    back = np.cross(knuckles.mean(0) - wrist, knuckles[0] - knuckles[-1])
    back = back / np.linalg.norm(back) * np.sign(back[2])
    return Arm(side, np.asarray(elbow, 'f8'), np.asarray(wrist, 'f8'), knuckles, back)


def _past_fore_edge(p, arm):
    """На сколько см точка ушла вдоль предплечья за нижнюю кромку его последней пластины."""
    t, theta, _, length = _coords(p, arm.elbow, arm.wrist)
    t0, t1, half, _ = FORE_TIERS[-1]
    return (t - t1 - FORE_CHEVRON * (1 - np.clip(np.abs(theta) / half, 0, 1))) * length


def arm_field(p, arm):
    """Пластины предплечья и плита кисти вместе; номер плиты кисти — len(FORE_TIERS).

    Последняя пластина предплечья заходит за запястье и закрывает начало плиты кисти, поэтому у плиты кисти
    расстояние «из-под кромки» считается от кромки предплечья, если та дальше её собственного начала."""
    f = field(p, arm.elbow, arm.wrist, FORE_TIERS, FORE_CHEVRON)
    h = field(p, arm.wrist, arm.knuckles.mean(0), HAND_TIERS, HAND_CHEVRON)
    past = _past_fore_edge(p, arm)
    h.gap = np.where(past >= 0, np.minimum(h.gap, past), h.gap)
    win = h.height > f.height
    for k in ('dir', 'height', 's', 'gap', 'fade'):
        getattr(f, k)[win] = getattr(h, k)[win]
    f.tier[win] = len(FORE_TIERS) + h.tier[win]
    return f


def knuckle_bump(p, normals, arm):
    """Бугры над костяшками (см, сдвиг вдоль arm.back): только на тыле кисти, на пальцах сходят на нет."""
    p = np.asarray(p, 'f8')
    hx, _, _, _ = _frame(arm.wrist, arm.knuckles.mean(0))
    total = np.zeros(len(p))
    for k in arm.knuckles:
        d = np.linalg.norm(p - (k + arm.back * KNUCKLE_UP), axis=1)
        x = np.clip((FINGER_KEEP + FINGER_FADE - (p - k) @ hx) / FINGER_FADE, 0, 1)
        total += KNUCKLE_H * np.exp(-(d / KNUCKLE_R) ** 2) * x * x * (3 - 2 * x)
    return np.where(np.asarray(normals, 'f8') @ arm.back > KNUCKLE_FACING, total, 0.0)


# --- лепка ---------------------------------------------------------------------------------------------------------

@dataclass
class Arms:
    arms: dict              # сторона -> Arm
    lift: np.ndarray        # [n] сдвиг вершины, см
    moved: np.ndarray       # номера сдвинутых вершин
    paint_rows: dict        # сторона -> строки треугольников кожи руки, под которыми можно красить


def arm_frames(edit):
    names, parents, q, t = mesh_skeleton(edit.pkg, edit.mesh)
    b = world_bones(names, parents, q, t)[0]
    return {side: arm_from_bones(side, b[n + 'ForeArm'], b[n + 'Hand'], [b[f'{n}Hand{f}1'] for f in FINGERS])
            for side, n in ((-1, 'Left'), (1, 'Right'))}


def bone_weights(edit):
    """[n, костей] веса костей каждой вершины по номерам скелета (карты костей у чанков свои)."""
    bi, bw = unpack_bones(edit.SK)
    W = np.zeros((len(edit.P), len(edit.names)))
    for sec in edit.mesh.sections:
        ch = edit.mesh.chunks[sec.chunk]
        v = np.arange(ch.base_vertex, ch.base_vertex + ch.rigid + ch.soft)
        bmap = np.array(ch.bone_map)
        for k in range(4):
            np.add.at(W, (v, bmap[np.minimum(bi[v, k], len(bmap) - 1)]), bw[v, k])
    return W


def _lower_arm(names, side):
    n = 'Left' if side < 0 else 'Right'
    return [i for i, b in enumerate(names) if b.startswith(n) and ('ForeArm' in b or 'Elbow' in b or b.startswith(n + 'Hand')
                                                                 or b.startswith(n + 'InHand'))]


def original_positions():
    from druza_testlib import load_original
    from mkx_skelmesh import read_mesh, read_streams
    pkg = load_original()
    return read_streams(pkg, read_mesh(pkg, 'Tremor_A'))['positions'].astype('f8')


def _groups(P0):
    return np.unique(np.round(P0, 3), axis=0, return_inverse=True)[1].ravel()


def _all_in_group(ok, g):
    acc = np.ones(g.max() + 1, bool)
    np.logical_and.at(acc, g, ok)
    return acc[g]


def _frames(edit, P0, moved):
    """Нормаль сдвинутой вершины — родная, повёрнутая так же, как повернулась поверхность вокруг её точки
    (как у наколенников): у слабо сдвинутых она почти родная, и на краю пластины нет ступеньки в освещении.
    Касательная — заново по новой форме."""
    tris = edit.tris[_rows(edit, SKIN)].astype('i8')
    group = _groups(P0)

    def surface(P):
        # в игре обход обратный: векторное произведение рёбер смотрит внутрь
        face = -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
        acc = np.zeros((group.max() + 1, 3))
        for k in range(3):
            np.add.at(acc, group[tris[:, k]], face)
        return _unit(acc[group])

    before, after = surface(P0), surface(edit.P.astype('f8'))
    N = _unit((edit.T[:, 4:7].astype('f8') - 127.5) / 127.5)
    N[moved] = _unit(_rotate(N[moved], before[moved], after[moved]))
    edit.T[moved] = tangent_frames(edit.P, edit.UV[:, :2], tris, N)[moved]


def apply(edit, original=None):
    """Пластины на обе руки. original — позиции оригинального меша (по умолчанию из backup/): вершины, которые
    основа уже сдвинула (чешуя «Друзы»), и всё, что с ними в одной точке, не трогаются."""
    P0 = edit.P.astype('f8').copy()
    original = original_positions() if original is None else original
    n_sec = len(edit.mesh.sections)
    skin = np.unique(edit.tris[_rows(edit, SKIN)])
    others = np.setdiff1d(np.unique(edit.tris[_rows(edit, [i for i in range(n_sec) if i not in SKIN])]), skin)
    W = bone_weights(edit)
    dominant = np.array(edit.names)[W.argmax(1)]
    thumb = np.char.find(dominant.astype(str), 'Thumb') >= 0
    g = _groups(P0)
    N0 = _unit((edit.T[:, 4:7].astype('f8') - 127.5) / 127.5)
    acc = np.zeros((g.max() + 1, 3))
    np.add.at(acc, g, N0)
    Ng = _unit(acc[g])                       # общая нормаль точки: у шва бугор не должен решаться по-разному
    is_skin = np.zeros(len(P0), bool)
    is_skin[skin] = True
    foreign = np.abs(P0 - original).max(1) > MOVED_EPS
    arms = arm_frames(edit)
    D = np.zeros_like(P0)
    rows = {}
    skin_rows = _rows(edit, SKIN)
    for side in (-1, 1):
        ok = is_skin & (P0[:, 1] * side > 0) & (W[:, _lower_arm(edit.names, side)].sum(1) >= ARM_WEIGHT) & ~thumb & ~foreign
        ok[others] = False
        ok = _all_in_group(ok, g)             # точка двигается, только если все её вершины свои
        sel = np.where(ok)[0]
        f = arm_field(P0[sel], arms[side])
        bump = knuckle_bump(P0[sel], Ng[sel], arms[side])
        D[sel] = (f.dir * f.height[:, None] + arms[side].back * bump[:, None]) * HEIGHT_SCALE
        rows[side] = skin_rows[ok[edit.tris[skin_rows]].all(1)]
    lift = np.linalg.norm(D, axis=1)
    moved = np.where(lift >= MIN_LIFT)[0]
    lift[lift < MIN_LIFT] = 0
    edit.P[moved] = (P0[moved] + D[moved]).astype('f4')
    _frames(edit, P0, moved)
    return Arms(arms, lift, moved, rows)


# --- атлас и краска ------------------------------------------------------------------------------------------------

def _tier_coords(p, arm, k):
    """s, расстояние из-под кромки и спад по углу в пластине k (сквозной номер, как tier у arm_field) без
    обрезки по её границам: по ним считается наклон канавки в соседних точках атласа."""
    F = len(FORE_TIERS)
    if k < F:
        a0, a1, tiers, chevron, j = arm.elbow, arm.wrist, FORE_TIERS, FORE_CHEVRON, k
    else:
        a0, a1, tiers, chevron, j = arm.wrist, arm.knuckles.mean(0), HAND_TIERS, HAND_CHEVRON, k - F
    t, theta, _, length = _coords(p, a0, a1)
    s, gap, fade = _tier(t, theta, tiers[j], chevron, tiers[j][0] if j == 0 else tiers[j - 1][1], length)
    if k >= F:
        past = _past_fore_edge(p, arm)
        gap = np.where(past >= 0, np.minimum(gap, past), gap)
    return s, gap, fade


def _foreign(edit, arms, size):
    """Точки атласа внутри чужих треугольников (кромка в одну точку не в счёт): тонкие соседи у локтя и
    большого пальца местами налезают на развёртку руки на несколько точек — их краска не трогает."""
    mine = np.concatenate([arms.paint_rows[-1], arms.paint_rows[1]])
    others = np.setdiff1d(_rows(edit, ATLAS_SECTIONS), mine)
    return erode(raster(edit.UV[edit.tris[others], :2], size), 1)


def _pixel_field(edit, arms, size, side):
    """Точки атласа под кожей руки side, их место на модели (поза привязки) и поле пластин там."""
    ys, xs, p3, dp = _place(edit, arms.paint_rows[side], size)
    keep = ~_foreign(edit, arms, size)[ys, xs]
    ys, xs, p3, dp = ys[keep], xs[keep], p3[keep], dp[keep]
    return ys, xs, p3, dp, arm_field(p3, arms.arms[side])


def _lines(f):
    """Сила тени под кромкой и светлой кромки (0..1); к краю пластины по углу обе сходят на нет вместе с ней."""
    on = f.height > 0
    dark = np.clip(1 - f.gap / SHADOW_CM, 0, 1) * f.fade * on
    lip = np.clip((f.s - LIP_FROM) / (1 - LIP_FROM), 0, 1) * f.fade * on
    return dark, lip


def diff_factor(edit, arms, size, side=1):
    """Множитель яркости Diff в точках атласа под рукой side: ys, xs, k."""
    ys, xs, _, _, f = _pixel_field(edit, arms, size, side)
    dark, lip = _lines(f)
    return ys, xs, (1 - SHADOW_DARK * dark) * (1 + LIP_LIGHT * lip)


def masks(edit, arms, size):
    """Где в атласе size×size пластины, тень под кромкой и светлая кромка (полные и любые)."""
    ys, xs, _, _, f = _pixel_field(edit, arms, size, 1)
    dark, lip = _lines(f)

    def mask(sel):
        m = np.zeros((size, size), bool)
        m[ys[sel], xs[sel]] = True
        return m

    return SimpleNamespace(plate=mask(f.height > 0), shadow=mask(dark > 0.8), lip=mask(lip > 0.8),
                           shadow_any=mask(dark > 0), lip_any=mask(lip > 0))


def groove_pixels(edit, arms, size):
    """Точки канавки под кромками: ys, xs, slope (добавка к xy карты нормалей на единицу её z), depth (0..1)
    и toward_gap (направление роста расстояния от кромки по осям атласа)."""
    ys, xs, p3, dp, f = _pixel_field(edit, arms, size, 1)
    sel = (f.height > 0) & (f.gap < GROOVE_W) & (f.fade > 0)
    ys, xs, p3, dp, tier = ys[sel], xs[sel], p3[sel], dp[sel], f.tier[sel]
    gap = np.zeros((len(ys), 3))
    fade = np.zeros((len(ys), 3))
    for k in np.unique(tier):
        m = tier == k
        for j, q in enumerate((p3[m], p3[m] + dp[m, 0], p3[m] + dp[m, 1])):
            _, gap[m, j], fade[m, j] = _tier_coords(q, arms.arms[1], k)
    depth = np.clip(1 - gap / GROOVE_W, 0, 1) ** 2 * fade
    H = -GROOVE_D * depth
    step = np.linalg.norm(dp, axis=2)                      # см на точку атласа по x и по y
    # xy карты нормалей — минус наклон высоты по осям атласа (как у пластины пояса, проверено по трещинам камня)
    slope = -(H[:, 1:] - H[:, :1]) / np.maximum(step, 1e-9)
    return SimpleNamespace(ys=ys, xs=xs, slope=slope, depth=depth[:, 0], toward_gap=_unit(gap[:, 1:] - gap[:, :1]))


def _covered(edit, size):
    return raster(edit.UV[edit.tris[_rows(edit, ATLAS_SECTIONS)], :2], size)


def allowed_mask(edit, arms, size):
    """Где краска может меняться: под кожей рук (обе смотрят в одни точки) и пустое место атласа рядом."""
    core = raster(edit.UV[edit.tris[arms.paint_rows[1]], :2], size)
    return core | (dilate(core, BLEED_PX * size // 2048) & ~_covered(edit, size))


def rock_share(edit, old, new):
    """Доля каменного прямоугольника предплечья (druza_paint.rock_rect), которую задела краска."""
    S = old.shape[0]
    lo, hi = rock_rect(edit)
    x0, y0, x1, y1 = (int(round(c * S)) for c in (*lo, *hi))
    return float((np.asarray(old)[y0:y1, x0:x1] != np.asarray(new)[y0:y1, x0:x1]).any(-1).mean())


def _paint_one(img, kind, edit, arms):
    mode = img.mode
    a = np.asarray(img.convert('RGBA')).astype('f8')
    S = a.shape[0]
    painted = np.zeros((S, S), bool)
    if kind == 'diff':
        ys, xs, k = diff_factor(edit, arms, S)
        hit = k != 1
        ys, xs, k = ys[hit], xs[hit], k[hit]
        a[ys, xs, :3] *= k[:, None]
    else:
        g = groove_pixels(edit, arms, S)
        ys, xs = g.ys, g.xs
        n = _decode(a[ys, xs, :3])
        n[:, :2] += g.slope * n[:, 2:3]
        a[ys, xs, :3] = _encode(n)
    painted[ys, xs] = True
    # левая рука смотрит в те же точки атласа, что правая, поэтому краска считается один раз; разгоняется
    # только RGB: A не менялась
    _bleed(a[..., :3], painted, ~_covered(edit, S), BLEED_PX * S // 2048)
    out = Image.fromarray(np.clip(np.round(a), 0, 255).astype('u1'))
    return out if mode == 'RGBA' else out.convert(mode)


def paint(edit, arms, diff, norm, pmsk):
    """Diff — тень под кромками и светлые кромки, Norm — канавка под кромками; Pmsk не меняется (на каменном
    рукаве у тела уже A = 255, а G и B — трещины и их свечение)."""
    return _paint_one(diff, 'diff', edit, arms), _paint_one(norm, 'norm', edit, arms), pmsk
