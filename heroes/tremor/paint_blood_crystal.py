"""«Кровавый кристалл»: перерисовка Тремора по маскам оригинала плюс красные кристаллы в приёмах.

Пишет skins/blood-crystal/: текстуры цвета, рельефа и блеска, skin.json для inject.py и превью.
"""
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'tools', 'out')
DST = os.path.join(HERE, 'skins', 'blood-crystal')
SEED = 1337
HI = 4096  # normal map: all geometry is drawn at this size
LO = 2048  # color and mask maps

# Crystals in moves: dark blood-red body, deep red glow. Originals are green/cyan.
CRYSTAL_BODY = [0.10, 0.004, 0.006, 1.0]
CRYSTAL_GLOW = [5.0, 0.18, 0.10, 1.0]
ROCKFIST = {'BaseColor': [0.45, 0.03, 0.04, 1.0], 'GlowColor': [1.6, 0.05, 0.03, 1.0],
            'GlowColor_Alt': [2.0, 0.15, 0.12, 1.0]}
# Thrown and summoned rock: fresh blood, brighter than the crystal stone.
INTERACT = {'BaseColor': [0.5, 0.025, 0.03, 1.0], 'GlowColor': [3.0, 0.1, 0.06, 1.0]}
PROJECTILE = {'BaseColor': CRYSTAL_BODY, 'GlowColor': CRYSTAL_GLOW, 'GlowColor_Alt': [0.5, 0.1, 0.1, 1.0]}
PARTICLES = [{'match': 'Crystal', 'hue_range': [70, 230], 'min_sat': 0.2, 'tint': [1.0, 0.02, 0.05], 'floor': 0.15}]
# Spikes of the crystal ball, the saw and their shards used Tremor_Projectile_Crystals_MAT, green compiled into its
# shader. All of them now go through Tremor_Buzzsaw_Crystal_MIC, which inherits the ball's stone and gets colors
# of its own: black basalt with a dull ember glow, dark against the red ball.
SPIKE_REFS = [
    {'object': 'Tremor_Projectile_Crystal_Sk', 'property': 'Materials', 'index': 1, 'to': 'Tremor_Buzzsaw_Crystal_MIC'},
    {'object': 'Tremor_Buzzsaw_Crystal_MIC', 'property': 'Parent', 'to': 'Tremor_Projectile_Crystal_MIC'},
]
SPIKE_COLORS = {'Tremor_Buzzsaw_Crystal_MIC': {'template': 'Tremor_Projectile_Crystal_MIC', 'colors': {
    'GlowColor': [1.4, 0.04, 0.03, 1.0], 'BaseColor': [0.035, 0.026, 0.026, 1.0]}}}
# Ground Pulse: a clear red cast over the rupture flash, chunks and dust; luminance stays about the same.
QUAKE = {'match': '^TR_Ground(Pound|Quake)_', 'multiply': [2.2, 0.55, 0.5]}
# Costume tints multiply the albedo in linear space, from a default of 1.0. The costume albedo is so dark that
# its specular and sky light, which ignore the tint, make up about 30% of a pixel: in game the cloth tint 0.27 only
# halved the pixel. Tints taken from previews that scaled the whole pixel are corrected for that.
# On leather ALTERNATE is the rivets and buckles.
#
# Main palette «Обсидиан и бронза»: the normal MICs set no colors in the original, so they get them added.
# Metal also takes the _AP_ copy's shine, so the bronze looks as it did under the Option button.
MAIN_CLOTH = [0.6, 0.62, 0.68, 1.0]
MAIN_LEATHER = [0.7, 0.72, 0.78, 1.0]
BRONZE = [1.11, 0.49, 0.2, 1.0]
# Option-button palette «Бордо и графит»: the game swaps the costume MICs for their _AP_ copies. The preview's
# bordeaux scaled green and blue by 0.1; with the 30% the tint cannot reach they stay at about a third.
BORDO_CLOTH = [2.46, 0.03, 0.03, 1.0]
BORDO_LEATHER = [0.46, 0.39, 0.39, 1.0]
# The _AP_ metal is far shinier than the costume: as bright as the bronze it replaces would look silver.
GRAPHITE = [0.44, 0.5, 0.61, 1.0]

SKIN = {
    'CHAR_Tremor_A': {
        'textures': {'Tremor_A1_Diff': 'Tremor_A1_Diff.png', 'Tremor_A1_Pmsk': 'Tremor_A1_Pmsk.png',
                     'Tremor_A1_Norm': 'Tremor_A1_Norm.png'},
        'materials': {
            'TR_A1_Skin_T1_Crystal_MIC': {
                'BaseColor': [0.42, 0.015, 0.03, 1.0],
                'ALTERNATE_AlbedoTint': [2.0, 0.22, 0.26, 1.0],
                'GlowColor': [2.6, 0.06, 0.04, 1.0],
                'GlowColor_Alt': [0.6, 0.08, 0.08, 1.0],
                'BaseColor_Alt': [7.5, 0.25, 0.15, 1.0],
            },
            # Crystal shell of the Crystallization move. Its shader scales the deep facets by (0.2, 0.2, 1),
            # which turns any blue in these tints purple: blue stays at zero so the facets go dark red.
            'Tremor_CrystalMimic_MIC': {
                'MainTint': [0.6, 0.03, 0.0, 1.0],
                'Refraction_Tint': [0.85, 0.08, 0.0, 0.0],
                'Environment_Tint': [0.75, 0.12, 0.0, 0.0],
            },
            'TR_A1_Cloth1_AP_MIC': {'PRIMARY_AlbedoTint': BORDO_CLOTH, 'ALTERNATE_AlbedoTint': BORDO_CLOTH},
            'TR_A1_Leather1_AP_MIC': {'PRIMARY_AlbedoTint': BORDO_LEATHER, 'ALTERNATE_AlbedoTint': GRAPHITE},
            'TR_A1_Leather2_AP_MIC': {'ALTERNATE_AlbedoTint': GRAPHITE},
            'TR_A1_Metal_AP_MIC': {'PRIMARY_AlbedoTint': GRAPHITE},
        },
        'scalars': {'TR_A1_Metal_MIC': {'PRIMARY_Specularity': 1.0, 'PRIMARY_Metallic': 0.95}},
        # No room for the colors in these exports: each drops scalar overrides that equal, bit for bit, the default
        # of every variant of its base material (CHAR_Costume_MAT, CHAR_Metal_MAT) in Startup.xxx, so the material
        # looks the same without them. Leather1 has room for its two colors only without their GUIDs.
        'add_colors': {
            'TR_A1_Leather2_AP_MIC': {
                'template': 'TR_A1_Leather1_AP_MIC', 'colors': {'PRIMARY_AlbedoTint': BORDO_LEATHER},
                'drop_scalars': ['PRIMARY_DetailNormal_Tiling', 'ALTERNATE_DetailNormal_Blend']},
            'TR_A1_Cloth1_MIC': {
                'template': 'TR_A1_Cloth1_AP_MIC',
                'colors': {'PRIMARY_AlbedoTint': MAIN_CLOTH, 'ALTERNATE_AlbedoTint': MAIN_CLOTH},
                'drop_scalars': ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Metallic', 'ALTERNATE_DetailAO_Blend']},
            'TR_A1_Leather1_MIC': {
                'template': 'TR_A1_Leather1_AP_MIC',
                'colors': {'PRIMARY_AlbedoTint': MAIN_LEATHER, 'ALTERNATE_AlbedoTint': BRONZE},
                'drop_scalars': ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Metallic']},
            'TR_A1_Leather2_MIC': {
                'template': 'TR_A1_Leather1_AP_MIC',
                'colors': {'PRIMARY_AlbedoTint': MAIN_LEATHER, 'ALTERNATE_AlbedoTint': BRONZE},
                'drop_scalars': ['PRIMARY_DetailNormal_Tiling', 'PRIMARY_Metallic', 'ALTERNATE_DetailNormal_Blend']},
            'TR_A1_Metal_MIC': {
                'template': 'TR_A1_Metal_AP_MIC', 'colors': {'PRIMARY_AlbedoTint': BRONZE},
                'drop_scalars': ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Roughness']},
        },
    },
    'Char_Tremor_A_ScriptAssets': {
        'materials': {'Tremor_CrystalRock_MIC': PROJECTILE, 'Tremor_Projectile_Crystal_MIC': PROJECTILE,
                      'Tremor_RockFist_Crystal_MIC': ROCKFIST, 'Tremor_InteractRock_MIC': INTERACT},
        'particles': PARTICLES + [QUAKE],
        'references': SPIKE_REFS,
        'own_colors': SPIKE_COLORS,
    },
    'TRAIT_TREMOR1_SCRIPTASSETS': {'particles': [QUAKE]},
    # Pose on the select screens: crystal fists formed and shattered by mesh particles.
    'UI_PS_TREMOR_SCRIPTASSETS': {'materials': {'Tremor_RockFist_Crystal_MIC': ROCKFIST}},
    'TRAIT_TREMOR3_SCRIPTASSETS': {
        'materials': {'Tremor_Projectile_Crystal_MIC': PROJECTILE, 'Tremor_InteractRock_MIC': INTERACT,
                      'Tremor_RockSumShort_MIC': {'BaseColor': [0.22, 0.16, 0.16, 1.0], 'GlowColor': [4.5, 0.16, 0.1, 1.0],
                                                  'GlowColor_Alt': [0.16, 0.03, 0.03, 1.0]}},
        'particles': PARTICLES,
        'references': SPIKE_REFS,
        'own_colors': SPIKE_COLORS,
    },
}


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode='edge')
        out = np.zeros_like(a)
        n = a.shape[axis]
        for i, w in enumerate(k):
            out += w * (p[i:i + n] if axis == 0 else p[:, i:i + n])
        a = out
    return a


def resize(a, size):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((size, size), Image.BILINEAR), np.float32)


def fractal_noise(size, octaves, rng, base=4):
    acc = np.zeros((size, size), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        acc += resize(rng.random((n, n)).astype(np.float32), size) * amp
        total += amp
        amp *= 0.55
    acc /= total
    return (acc - acc.min()) / (acc.max() - acc.min())


def canvas():
    img = Image.new('L', (HI, HI), 0)
    return img, ImageDraw.Draw(img)


def as_float(img):
    return np.asarray(img, np.float32) / 255.0


def ellipse(cx, cy, a, b, angle, n=14):
    ca, sa = math.cos(angle), math.sin(angle)
    return [(cx + a * math.cos(t) * ca - b * math.sin(t) * sa, cy + a * math.cos(t) * sa + b * math.sin(t) * ca)
            for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def blob(rng, cx, cy, r, n=28):
    harmonics = [(k, rng.uniform(0, 0.22 / k ** 0.6), rng.uniform(0, 2 * math.pi)) for k in range(2, 7)]
    pts = []
    for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
        rr = r * (1 + sum(a * math.sin(k * t + ph) for k, a, ph in harmonics))
        pts.append((cx + rr * math.cos(t), cy + rr * math.sin(t)))
    return pts


def pick_points(rng, mask, count):
    """Random pixel positions (HI space) where mask is set, density proportional to mask."""
    small = resize(mask, 256)
    w = np.clip(small, 0, None).ravel()
    idx = rng.choice(w.size, size=count, p=w / w.sum())
    cell = HI / 256
    return [((i % 256 + rng.random()) * cell, (i // 256 + rng.random()) * cell) for i in idx]


def regions(diff, pmsk):
    rgb = diff[..., :3] / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    m = {'lum': lum}
    m['gold'] = smoothstep(0.45, 0.65, sat) * smoothstep(0.35, 0.55, mx) * ((hue > 18) & (hue < 60))
    m['skin'] = smoothstep(0.12, 0.25, sat) * smoothstep(0.3, 0.45, lum) * ((hue < 30) | (hue > 340)) * (1 - m['gold'])
    m['metal'] = smoothstep(0.12, 0.04, sat) * smoothstep(0.25, 0.4, lum) * (1 - m['skin'])
    m['rock'] = smoothstep(0.4, 0.7, pmsk[..., 3] / 255.0) * (1 - m['gold'])
    m['cracks'] = smoothstep(0.15, 0.6, pmsk[..., 1] / 255.0)
    m['cloth'] = (pmsk[..., 0] < 20).astype(np.float32) * (1 - m['rock'])
    rest = (1 - m['skin']) * (1 - m['metal']) * (1 - m['rock']) * (1 - m['gold'])
    m['leather'] = rest * (1 - m['cloth'])
    return m


def face_mask():
    """Face on the head shell (UV space): the generic masks take its darker skin for leather."""
    ys, xs = np.mgrid[0:LO, 0:LO].astype(np.float32)
    d = ((xs - 375) / 330) ** 2 + ((ys - 290) / 345) ** 2
    return smoothstep(1.0, 0.65, d)


def splatter(rng, eligible):
    """Impact spatter: an elongated smear, then drops thrown in a cone along one direction.

    Returns (coverage, freshness, thickness); thickness lets the skin show through thin blood.
    """
    cov_img, cov = canvas()
    fresh_img, fresh = canvas()
    for cx, cy in pick_points(rng, eligible, 18):
        size = rng.uniform(70, 200)
        heading = rng.uniform(0, 2 * math.pi)
        spread = rng.uniform(0.5, 1.1)
        f = rng.random() ** 0.8
        shade = int(255 * f)
        core_len = size * rng.uniform(0.35, 0.7)
        for k in range(int(rng.uniform(3, 6))):
            t = k / 5
            x = cx + core_len * t * math.cos(heading) + rng.normal(0, size * 0.04)
            y = cy + core_len * t * math.sin(heading) + rng.normal(0, size * 0.04)
            pts = blob(rng, x, y, size * rng.uniform(0.12, 0.26) * (1 - 0.5 * t))
            cov.polygon(pts, fill=255)
            fresh.polygon(pts, fill=min(255, shade + 50))
        for _ in range(int(rng.uniform(150, 420))):
            ang = heading + rng.normal(0, spread)
            d = size * (0.2 + 1.9 * rng.random() ** 1.3)
            big = rng.random() ** 3
            r = max(0.8, size * (0.012 + 0.07 * big) * (1.25 - d / (2.4 * size)))
            x, y = cx + d * math.cos(ang), cy + d * math.sin(ang)
            pts = ellipse(x, y, r * (1 + 2.2 * rng.random() ** 2 * d / size), r, ang, n=10)
            cov.polygon(pts, fill=255)
            fresh.polygon(pts, fill=shade)
    thickness = 0.45 + 0.55 * fractal_noise(HI, 6, rng, base=24)
    return blur(as_float(cov_img), 0.7) * eligible, as_float(fresh_img), thickness


def cuts(rng, skin):
    """Gashes on bare skin: groove core with raised lips. Returns (core, lips) masks."""
    core_img, core = canvas()
    lips_img, lips = canvas()
    for cx, cy in pick_points(rng, skin, 12):
        ang = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(80, 240)
        width = rng.uniform(5, 9)
        bend = rng.uniform(-0.35, 0.35)
        pts = []
        for t in np.linspace(-0.5, 0.5, 9):
            a = ang + bend * t
            pts.append((cx + t * length * math.cos(a), cy + t * length * math.sin(a)))
        for j in range(len(pts) - 1):
            taper = 1 - abs(j / (len(pts) - 2) - 0.5) * 1.4
            lips.line([pts[j], pts[j + 1]], fill=255, width=max(2, int(width * 2.4 * taper)))
            core.line([pts[j], pts[j + 1]], fill=255, width=max(1, int(width * taper)))
    return as_float(core_img), as_float(lips_img)


def scratches(rng, mask, count, length, width):
    img, draw = canvas()
    for x, y in pick_points(rng, mask, count):
        ang = rng.uniform(0, 2 * math.pi)
        ln = rng.uniform(*length)
        draw.line([(x, y), (x + ln * math.cos(ang), y + ln * math.sin(ang))], fill=255, width=int(rng.choice(width)))
    return as_float(img)


def fractures(rng, cell=72):
    """Cracked-stone network: thin lines where the two nearest jittered cell points are equidistant."""
    n = HI // cell + 2
    pts = (np.arange(n)[:, None, None] * 0 + np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing='xy'), -1)
           + rng.random((n, n, 2))) * cell
    warp = (fractal_noise(HI // 4, 4, rng, base=4) - 0.5) * 28
    warp = resize(warp, HI)
    ys, xs = np.mgrid[0:HI, 0:HI].astype(np.float32)
    xs += warp
    ys += warp[::-1]
    gx, gy = (xs // cell).astype(np.int32), (ys // cell).astype(np.int32)
    f1 = np.full((HI, HI), 1e9, np.float32)
    f2 = np.full((HI, HI), 1e9, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx = np.clip(gx + dx, 0, n - 1)
            cy = np.clip(gy + dy, 0, n - 1)
            p = pts[cy, cx]
            d = np.sqrt((p[..., 0] - xs) ** 2 + (p[..., 1] - ys) ** 2)
            f2 = np.where(d < f1, f1, np.minimum(f2, d))
            f1 = np.minimum(f1, d)
    return 1 - smoothstep(0.0, 2.2, f2 - f1)


def up(a):
    return resize(a, HI)


def down(a):
    return resize(a, LO)


def relief_normals(norm, height, strength):
    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) / 2
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) / 2
    n1 = norm[..., :3] / 127.5 - 1
    # Calibrated on the original map: a bump tilts x away from +x and y away from image-down.
    n2x, n2y = -strength * gx, -strength * gy
    nx, ny, nz = n1[..., 0] + n2x, n1[..., 1] + n2y, n1[..., 2]
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    out = np.stack([nx / ln, ny / ln, nz / ln], -1)
    return np.dstack([np.clip((out + 1) * 127.5, 0, 255), norm[..., 3]]).astype(np.uint8)


def paint(diff, pmsk, norm):
    rng = np.random.default_rng(SEED)
    m = regions(diff, pmsk)
    lum = m['lum']

    eligible = up(np.clip(m['skin'] + m['leather'] + m['cloth'] + 0.6 * m['metal'], 0, 1) * (1 - m['rock']))
    blood, fresh, thick = splatter(rng, eligible)
    cut_core, cut_lips = cuts(rng, up(m['skin'] * smoothstep(0.6, 0.9, down(blur(up(m['skin']), 6)))))
    cut_core, cut_lips = cut_core * up(m['skin']), cut_lips * up(m['skin'])
    wound_blood = np.clip(blur(cut_lips, 6) * 1.6, 0, 1) * up(m['skin'])
    scr_metal = scratches(rng, up(m['metal']), 1800, (8, 45), (1, 1, 2)) * up(m['metal'])
    scr_leather = scratches(rng, up(m['leather']), 1200, (10, 60), (1, 2)) * up(m['leather'])
    scr_skin = scratches(rng, up(m['skin']), 260, (12, 40), (1,)) * up(m['skin'])
    frac = fractures(rng) * up(m['rock']) * (1 - up(m['cracks']))

    height = (-0.9 * blur(scr_metal + scr_leather, 0.6) - 0.45 * blur(scr_skin, 0.6)
              + 0.55 * blur(cut_lips, 2.0) - 1.6 * blur(cut_core, 1.2)
              + 0.22 * blur(blood, 1.5) - 0.8 * blur(frac, 0.7))
    new_norm = relief_normals(norm, height, strength=1.1)

    # Color, at LO.
    rgb = diff[..., :3] / 255.0
    shade = np.power(lum, 1.05)[..., None]
    out = shade * np.array([0.44, 0.38, 0.36], np.float32)
    for key, tone in (('skin', [0.72, 0.70, 0.70]), ('metal', [0.56, 0.57, 0.61]), ('rock', [0.50, 0.49, 0.53])):
        w = m[key][..., None]
        out = out * (1 - w) + shade * np.array(tone, np.float32) * w
    blood_red = np.array([0.45, 0.03, 0.04], np.float32)
    out = out * (1 - m['gold'][..., None]) + blood_red * (0.4 + lum[..., None]) * m['gold'][..., None]
    crack_w = (m['cracks'] * m['rock'])[..., None]
    out = out * (1 - crack_w) + blood_red * (0.6 + 0.6 * lum[..., None]) * crack_w
    out *= (0.82 + 0.3 * fractal_noise(LO, 6, rng, base=6))[..., None]

    sm, sl, sk = down(scr_metal), down(scr_leather), down(scr_skin)
    out += (0.28 * sm + 0.07 * sl + 0.015 * sk)[..., None] * np.array([0.9, 0.9, 0.95], np.float32)
    out *= (1 - 0.45 * down(frac))[..., None]
    # Blurred brightness keeps the dark gutter between UV islands out, so no halo bleeds in at far mips.
    face = (face_mask() * (1 - m['rock']) * smoothstep(0.24, 0.34, blur(lum.astype(np.float32), 8)))[..., None]
    face_col = (0.75 * lum[..., None] * np.array([1.0, 0.95, 0.93], np.float32) + 0.25 * rgb) * 0.9
    out = out * (1 - face) + face_col * face

    cov = np.clip(down(blood * thick) + down(wound_blood) * 0.9, 0, 1)
    fr = np.clip(down(fresh) * down(blood) + down(wound_blood), 0, 1)
    ring = np.clip(cov - blur(cov, 2.5), 0, 1)  # dried blood darkens at the rim
    dried_col = np.array([0.15, 0.025, 0.02], np.float32)
    fresh_col = np.array([0.30, 0.01, 0.018], np.float32)
    bcol = dried_col * (1 - fr[..., None]) + fresh_col * fr[..., None]
    bcol = bcol * (0.75 + 0.5 * shade) * (1 - 0.6 * ring[..., None])
    a = (0.95 * cov)[..., None]
    out = out * (1 - a) + bcol * a
    core = np.clip(down(cut_core) * 1.5, 0, 1)[..., None]
    out = out * (1 - core) + np.array([0.07, 0.004, 0.006], np.float32) * core
    new_diff = np.dstack([np.clip(out, 0, 1) * 255.0, diff[..., 3]]).astype(np.uint8)

    # Gloss (Pmsk.R): fresh blood and wounds wet, dried blood matte, scratched metal brighter.
    spec = pmsk[..., 0] / 255.0
    spec = np.clip(spec + 0.12 * sm, 0, 1)
    wet = 0.22 + 0.68 * fr
    spec = spec * (1 - cov) + wet * cov
    spec = np.maximum(spec, 0.95 * core[..., 0])
    glow = np.clip(pmsk[..., 1] / 255.0 + 0.22 * down(frac), 0, 1)
    new_pmsk = np.dstack([spec * 255.0, glow * 255.0, pmsk[..., 2], pmsk[..., 3]]).astype(np.uint8)
    return new_diff, new_pmsk, new_norm


def lit(diff_rgba, norm_rgba, box):
    """Preview: the color map lit by one light from the upper left through the normal map."""
    d = np.asarray(Image.fromarray(diff_rgba).crop(box).resize((box[2] - box[0], box[3] - box[1])), np.float32)[..., :3] / 255
    nb = tuple(v * 2 for v in box)
    n = np.asarray(Image.fromarray(norm_rgba).crop(nb).resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS),
                   np.float32)[..., :3] / 127.5 - 1
    light = np.array([-0.5, 0.55, 0.67])
    light /= np.linalg.norm(light)
    lam = np.clip(n[..., 0] * light[0] + n[..., 1] * light[1] + n[..., 2] * light[2], 0, 1)[..., None]
    return np.clip(d * (0.25 + 1.6 * lam) * 1.6, 0, 1)


def previews(diff, norm, new_diff, new_norm):
    Image.fromarray(new_diff).convert('RGB').resize((1024, 1024), Image.LANCZOS).save(
        os.path.join(DST, 'preview_diff.jpg'), quality=88)
    rows = []
    for box in ((0, 1300, 700, 2000), (1050, 1200, 1750, 1900)):
        before, after = lit(diff, norm, box), lit(new_diff, new_norm, box)
        rows.append(np.concatenate([before, np.ones((before.shape[0], 8, 3)), after], 1))
    sheet = np.concatenate([rows[0], np.ones((8, rows[0].shape[1], 3)), rows[1]], 0)
    Image.fromarray((sheet * 255).astype(np.uint8)).save(os.path.join(DST, 'preview_relief.jpg'), quality=88)


def load(name):
    return np.asarray(Image.open(os.path.join(SRC, name + '.png')).convert('RGBA'), np.float32)


def main():
    os.makedirs(DST, exist_ok=True)
    diff, pmsk, norm = load('Tremor_A1_Diff'), load('Tremor_A1_Pmsk'), load('Tremor_A1_Norm')
    new_diff, new_pmsk, new_norm = paint(diff, pmsk, norm)
    Image.fromarray(new_diff).save(os.path.join(DST, 'Tremor_A1_Diff.png'))
    Image.fromarray(new_pmsk).save(os.path.join(DST, 'Tremor_A1_Pmsk.png'))
    Image.fromarray(new_norm).save(os.path.join(DST, 'Tremor_A1_Norm.png'))
    previews(diff.astype(np.uint8), norm.astype(np.uint8), new_diff, new_norm)
    with open(os.path.join(DST, 'skin.json'), 'w') as f:
        json.dump(SKIN, f, indent=2)
    print('saved to', DST)


if __name__ == '__main__':
    main()
