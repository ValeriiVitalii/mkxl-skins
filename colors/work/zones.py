"""Маски зон (ткань / свечение / кожа / броня) для двух скриншотов Лю Кана.

Полигоны заданы в пикселях исходных скриншотов и только ограничивают область,
внутри которой зона уточняется по оттенку: при холодном свете сцены бордовая ткань
уходит в hue 245-330, сталь брони держится около 220, кожа — 228-250, поэтому
одного порога по цвету на весь кадр не хватает.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter


def rgb2hsv(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1)
    mn = a.min(-1)
    d = mx - mn
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4))
    h = np.where(d < 1e-6, 0, h) / 6.0
    return h % 1.0, s, mx


def hsv2rgb(h, s, v):
    h6 = (h % 1.0) * 6
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def poly(size, pts, blur=3):
    m = Image.new('L', size, 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    if blur:
        m = m.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(m).astype(float) / 255


def polys(size, lst, blur=3):
    out = np.zeros((size[1], size[0]))
    for p in lst:
        out = np.maximum(out, poly(size, p, blur))
    return out


REV = dict(
    src='refs/liu_revenant_prizrak.png',
    crop=(300, 170, 1460, 1330),
    char=[(800, 215), (870, 198), (940, 212), (992, 258), (1016, 330), (1028, 430), (1024, 520), (1040, 548),
          (1100, 540), (1190, 575), (1325, 548), (1300, 615), (1250, 640), (1300, 655), (1350, 690), (1410, 735),
          (1442, 800), (1425, 855), (1380, 885), (1300, 895), (1200, 905), (1175, 960), (1130, 990), (1100, 1050),
          (1092, 1120), (1080, 1180), (1105, 1200), (1115, 1285), (1125, 1340), (1150, 1465), (600, 1465),
          (640, 1380), (685, 1295), (690, 1205), (715, 1180), (700, 1100), (672, 1040), (640, 960), (598, 890),
          (480, 885), (380, 865), (328, 812), (330, 760), (362, 712), (405, 668), (420, 640), (470, 630),
          (425, 553), (520, 566), (548, 550), (640, 578), (715, 555), (742, 540), (733, 520), (728, 430),
          (738, 330), (768, 258)],
    hair=[(800, 205), (940, 205), (1000, 260), (1030, 420), (1028, 545), (960, 600), (800, 600), (735, 545),
          (725, 420), (760, 260)],
    band=[[(790, 292), (985, 292), (985, 368), (790, 368)]],
    wraps=[[(395, 655), (560, 670), (735, 690), (770, 760), (760, 850), (430, 865), (395, 800)],
           [(1020, 730), (1160, 690), (1290, 672), (1385, 700), (1400, 880), (1020, 870)]],
    belt=[[(680, 1180), (1125, 1180), (1135, 1315), (675, 1315)]],
    face=[[(795, 350), (962, 350), (985, 420), (975, 500), (940, 560), (930, 600), (830, 600), (820, 560),
           (790, 500), (782, 420)]],
    body_skin=[[(322, 700), (400, 655), (430, 632), (610, 632), (625, 668), (440, 700), (400, 720), (400, 870),
                (325, 860)],
               [(1160, 630), (1300, 640), (1365, 690), (1448, 790), (1432, 872), (1392, 885), (1392, 720),
                (1300, 680), (1170, 692)],
               [(835, 640), (905, 660), (915, 730), (910, 835), (840, 840), (822, 770)]],
    eyes=[],
    glow_ymax=1000,
)

EMP = dict(
    src='refs/liu_dark_emperor.png',
    crop=(290, 110, 1510, 1330),
    char=[(830, 185), (900, 168), (970, 180), (1030, 225), (1055, 300), (1062, 400), (1050, 490), (1075, 520),
          (1150, 520), (1182, 468), (1202, 520), (1290, 590), (1335, 583), (1342, 630), (1400, 640),
          (1445, 690), (1495, 760), (1500, 820), (1470, 860), (1400, 872), (1280, 882), (1210, 900),
          (1195, 960), (1155, 1000), (1148, 1100), (1175, 1150), (1195, 1220), (1200, 1300), (1190, 1400),
          (1180, 1475), (640, 1475), (650, 1380), (690, 1250), (700, 1160), (690, 1100), (700, 1040),
          (650, 960), (640, 900), (560, 882), (420, 882), (330, 852), (293, 800), (298, 740), (306, 678),
          (370, 690), (440, 650), (520, 640), (590, 600), (600, 530), (680, 520), (760, 540), (800, 520),
          (790, 480), (782, 400), (790, 300), (805, 225)],
    hair=[(830, 175), (970, 175), (1040, 225), (1065, 400), (1055, 500), (980, 580), (830, 580), (790, 500),
          (780, 400), (800, 225)],
    band=[[(815, 278), (960, 278), (960, 332), (815, 332)]],
    wraps=[[(290, 660), (700, 650), (860, 700), (1000, 660), (1110, 650), (1125, 885), (290, 885)]],
    belt=[[(675, 1075), (1195, 1075), (1205, 1175), (675, 1175)]],
    face=[[(805, 335), (962, 335), (990, 400), (980, 480), (945, 545), (940, 600), (850, 600), (850, 550),
           (815, 500), (798, 420)]],
    body_skin=[[(822, 598), (880, 582), (965, 640), (1000, 688), (965, 712), (900, 700), (850, 665)],
               [(838, 742), (905, 738), (915, 800), (845, 805)]],
    eyes=[[(808, 358), (872, 358), (872, 390), (808, 390)], [(915, 355), (980, 355), (980, 390), (915, 390)]],
    glow_ymax=1000,
)


def build(cfg):
    im = Image.open(cfg['src']).convert('RGB')
    size = im.size
    a = np.asarray(im).astype(float) / 255
    h, s, v = rgb2hsv(a)
    hd = h * 360
    char = poly(size, cfg['char'], 4)
    yy = np.arange(size[1])[:, None] * np.ones((1, size[0]))

    # свечение: жёлто-оранжевый насыщенный, только на персонаже и выше пояса
    glow = (smooth(10, 20, hd) * (1 - smooth(60, 72, hd)) * smooth(0.36, 0.52, s) * smooth(0.07, 0.15, v)
            * char * (yy < cfg['glow_ymax']))
    glow = np.clip(gaussian_filter(glow, 0.8) * 1.25, 0, 1)

    skin_face = polys(size, cfg['face'], 3)
    skin_body = polys(size, cfg['body_skin'], 3)

    is_cloth_hue = np.maximum(smooth(236, 247, hd), 1 - smooth(8, 16, hd)) * smooth(0.06, 0.12, s) * smooth(0.02, 0.06, v)
    # повязка ярко освещена и местами почти белая, поэтому порог насыщенности ниже, чем у обмоток
    band = polys(size, cfg['band'], 2) * smooth(248, 262, hd) * smooth(0.04, 0.10, s) * smooth(0.10, 0.18, v)
    wraps = polys(size, cfg['wraps'], 3) * is_cloth_hue * (1 - smooth(0.62, 0.78, v)) * (1 - skin_body)
    belt = polys(size, cfg['belt'], 3) * is_cloth_hue
    cloth = {k: np.clip(m * (1 - glow) * char, 0, 1) for k, m in dict(band=band, wraps=wraps, belt=belt).items()}
    cloth_all = np.clip(sum(cloth.values()), 0, 1)

    skin = np.clip(np.maximum(skin_face * (1 - cloth['band']), skin_body) * (1 - glow) * char, 0, 1)
    skin = skin * smooth(0.04, 0.10, v)

    eyes = polys(size, cfg['eyes'], 2) * glow if cfg['eyes'] else np.zeros_like(glow)
    cracks = np.clip(glow - eyes, 0, 1)

    hair = poly(size, cfg['hair'], 4)
    armor = char * (1 - hair) * (1 - cloth_all) * (1 - glow) * (1 - skin)
    # нейтрально-серое (текст меню, штрихи снега) не трогаем
    armor = np.clip(armor * smooth(0.10, 0.20, s) * smooth(200, 208, hd) * (1 - smooth(236, 246, hd)), 0, 1)

    return dict(rgb=a, h=h, s=s, v=v, char=char, cracks=cracks, eyes=eyes, skin=skin, armor=armor, **cloth)


def debug(cfg, out):
    z = build(cfg)
    base = z['rgb'] * 1.6
    ov = base.copy()
    cols = dict(band=(1, 0, 0), wraps=(1, 0.2, 0.6), belt=(1, 0.5, 0), cracks=(0, 1, 0), eyes=(1, 1, 1),
                skin=(0, 0.5, 1), armor=(1, 1, 0))
    for k, c in cols.items():
        m = z[k][..., None] * 0.6
        ov = ov * (1 - m) + np.array(c) * m
    x0, y0, x1, y1 = cfg['crop']
    Image.fromarray((np.clip(ov, 0, 1) * 255).astype(np.uint8)).crop((x0, y0, x1, y1)).save(out)


if __name__ == '__main__':
    debug(REV, 'colors/work/dbg_rev.png')
    debug(EMP, 'colors/work/dbg_emp.png')
