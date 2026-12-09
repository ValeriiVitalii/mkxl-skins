import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from lib import *

S = 2  # supersampling
OK, MID, BAD, REF = (70, 185, 110), (225, 180, 60), (220, 78, 66), (120, 165, 230)
SKIN, HAIR, LINE = (150, 156, 176), (38, 42, 56), (12, 13, 18)


class Fig:
    def __init__(self, d, cx, y0, k=1.25):
        self.d, self.cx, self.y0, self.k = d, cx, y0, k * S

    def P(self, pts):
        return [(self.cx + x * self.k, self.y0 + y * self.k) for x, y in pts]

    def poly(self, pts, fill, mirror=False):
        self.d.polygon(self.P(pts), fill=fill, outline=LINE, width=2 * S)
        if mirror:
            self.d.polygon(self.P([(-x, y) for x, y in pts]), fill=fill, outline=LINE, width=2 * S)

    def ell(self, box, fill):
        (x0, y0), (x1, y1) = self.P([(box[0], box[1]), (box[2], box[3])])
        self.d.ellipse([x0, y0, x1, y1], fill=fill, outline=LINE, width=2 * S)

    def line(self, pts, fill=LINE, w=2, mirror=False):
        self.d.line(self.P(pts), fill=fill, width=w * S)
        if mirror:
            self.d.line(self.P([(-x, y) for x, y in pts]), fill=fill, width=w * S)

    def body(self, hair_c, arms_c=SKIN, topknot=False):
        self.poly([(-52, 40), (-45, 10), (0, 0), (45, 10), (52, 40), (62, 175), (30, 150), (-30, 150), (-62, 175)], hair_c)
        if topknot:
            self.ell((-18, -24, 18, 10), hair_c)
        self.poly([(-85, 140), (-118, 150), (-130, 250), (-134, 345), (-102, 350), (-98, 255)], arms_c, mirror=True)
        self.ell((-134, 345, -100, 380), arms_c)
        self.ell((100, 345, 134, 380), arms_c)
        self.poly([(-72, 350), (72, 350), (82, 480), (10, 480), (0, 410), (-10, 480), (-82, 480)], (58, 62, 78))
        self.poly([(-16, 108), (16, 108), (18, 138), (-18, 138)], SKIN)
        self.ell((-38, 20, 38, 112), SKIN)

    def wraps(self, c):
        self.poly([(-131, 262), (-99, 266), (-102, 350), (-134, 345)], c, mirror=True)
        for y in (285, 308, 330):
            self.line([(-132, y), (-101, y + 6)], mirror=True)


def mk1(f):
    f.body(REF, topknot=True)
    f.wraps(REF)
    f.poly([(-85, 136), (85, 136), (72, 330), (-72, 330)], REF)
    f.poly([(-85, 138), (-119, 150), (-125, 208), (-92, 210)], REF, mirror=True)       # short sleeves
    f.poly([(-13, 136), (13, 136), (0, 262)], SKIN)                                     # open chest
    for y in (180, 215, 250):
        f.line([(-22, y), (22, y)], w=3)
    f.poly([(52, 132), (100, 140), (106, 182), (62, 176)], (84, 112, 160))              # flat shoulder piece
    f.line([(60, 176), (-66, 300)], w=4)                                                # strap
    f.poly([(-76, 296), (76, 296), (76, 352), (-76, 352)], REF)                         # wide sash
    f.poly([(-64, 352), (-30, 352), (-22, 452), (-58, 440)], REF)                       # sash tails
    f.poly([(18, 352), (72, 352), (64, 428), (26, 414)], (84, 112, 160))                # hip flap
    f.poly([(-39, 42), (39, 42), (39, 59), (-39, 59)], REF)


def rev(f):
    f.body(MID)
    f.wraps(OK)
    f.poly([(-85, 136), (85, 136), (72, 330), (-72, 330)], MID)
    for i in range(-70, 80, 20):
        f.line([(i, 140), (i + 30, 225)], w=1)
        f.line([(i + 30, 140), (i, 225)], w=1)
    f.line([(-78, 228), (78, 228)])
    f.line([(-74, 270), (74, 270)])
    f.poly([(-30, 100), (-16, 104), (-18, 150), (-40, 140)], MID, mirror=True)          # high collar
    f.poly([(-58, 126), (-150, 92), (-124, 120), (-180, 124), (-142, 146), (-170, 168), (-96, 172), (-60, 160)], BAD, mirror=True)
    f.poly([(-74, 322), (74, 322), (74, 350), (-74, 350)], OK)
    for x in range(-70, 70, 16):
        f.line([(x, 348), (x + 12, 324)], w=1)
    f.poly([(-39, 42), (39, 42), (39, 59), (-39, 59)], OK)


def de(f):
    f.body(MID, arms_c=BAD)
    for y in (175, 215, 290, 325):
        f.poly([(-131, y), (-152, y - 10), (-130, y + 18)], BAD, mirror=True)
    f.poly([(-85, 136), (85, 136), (72, 330), (-72, 330)], MID)
    f.line([(-80, 200), (0, 232), (80, 200)])
    f.line([(-76, 262), (0, 290), (76, 262)])
    f.ell((-156, 104, -66, 192), BAD)
    f.ell((66, 104, 156, 192), BAD)
    for tri in ([(-135, 116), (-152, 62), (-116, 108)], [(-154, 140), (-196, 124), (-152, 162)], [(-104, 110), (-98, 70), (-84, 112)]):
        f.poly(tri, BAD, mirror=True)
    f.poly([(-74, 318), (74, 318), (74, 350), (-74, 350)], MID)
    f.ell((-22, 310, 22, 358), BAD)
    f.ell((-10, 326, -2, 336), LINE)
    f.ell((2, 326, 10, 336), LINE)
    f.poly([(-39, 42), (39, 42), (39, 59), (-39, 59)], OK)


def main():
    W, H = 1500, 1290
    im = Image.new('RGB', (W * S, H * S), (16, 18, 24))
    d = ImageDraw.Draw(im)
    cols = [
        ('Лю Кан в MK1 (2023)', 'ориентир', mk1, [
            (REF, 'Повязка-бандана, волосы длинные, полусобраны в пучок'),
            (REF, 'Плечи чистые: только плоская кожаная накладка с ремнём'),
            (REF, 'Тканевая куртка со стойкой, грудь открыта, застёжки-петли'),
            (REF, 'Короткие рукава, предплечья в обмотках'),
            (REF, 'Широкий кушак с узлом и свисающими концами'),
            (REF, 'Широкие штаны с узором дракона, набедренная накладка')]),
        ('«Призрак»', 'ближе к MK1', rev, [
            (OK, 'Повязка есть; волосы длинные, но без пучка'),
            (BAD, 'Плечи: огромные «крылья» — главный мешающий элемент'),
            (MID, 'Чешуйчатый нагрудник с воротом — перерисовать в куртку'),
            (OK, 'Руки открыты, предплечья в обмотках — как в MK1'),
            (OK, 'Тканевый пояс-жгут — почти готовый кушак'),
            (MID, 'Низ на скриншоте не виден — проверить в игре')]),
        ('«Тёмный император»', 'дальше от MK1', de, [
            (OK, 'Повязка есть; волосы длинные, но без пучка'),
            (BAD, 'Плечи: шипастые купола, ещё массивнее'),
            (MID, 'Сплошные латы вместо ткани'),
            (BAD, 'Руки полностью закрыты латами с шипами'),
            (MID, 'Тканевый пояс есть, но поверх — пряжка-череп'),
            (MID, 'Низ: черепа и пластины')]),
    ]
    cw = W // 3
    d.text((28 * S, 18 * S), 'Силуэты: MK1 против двух костюмов-баз', fill=(255, 255, 255), font=font(40 * S, True))
    lx = 28 * S
    for lab, c in [('совпадает с MK1', OK), ('правится текстурой', MID), ('мешает', BAD), ('ориентир MK1', REF)]:
        d.rectangle([lx, 76 * S, lx + 22 * S, 98 * S], fill=c)
        d.text((lx + 30 * S, 74 * S), lab, fill=(200, 205, 220), font=font(21 * S))
        lx += 30 * S + d.textlength(lab, font=font(21 * S)) + 36 * S
    for i, (title, sub, fn, rows) in enumerate(cols):
        x0 = i * cw * S
        cx = x0 + cw * S // 2
        t = font(30 * S, True)
        d.text((cx - d.textlength(title, font=t) / 2, 122 * S), title, fill=(255, 255, 255), font=t)
        t2 = font(21 * S)
        d.text((cx - d.textlength(sub, font=t2) / 2, 160 * S), sub, fill=(170, 180, 200), font=t2)
        fn(Fig(d, cx, 225 * S))
        y = 850 * S
        f = font(20 * S)
        for c, text in rows:
            lines = wrap(d, text, f, (cw - 90) * S)
            d.ellipse([x0 + 30 * S, y + 4 * S, x0 + 46 * S, y + 20 * S], fill=c)
            for li, line in enumerate(lines):
                d.text((x0 + 58 * S, y + li * 25 * S), line, fill=(232, 235, 245), font=f)
            y += (len(lines) * 25 + 9) * S
        if i:
            d.line([(x0, 120 * S), (x0, (H - 20) * S)], fill=(50, 56, 72), width=S)
    im = im.resize((W, H), Image.LANCZOS)
    im.save(OUT + '/compare_silhouettes.png')
    print(im.size)


main()
