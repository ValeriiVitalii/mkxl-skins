"""Картинки комплекта для окна переключателя: боец по слоям и карточки предметов.

Снять на арене каждое сочетание предметов нельзя, их сотни, поэтому окно складывает бойца из рендеров: кадр без
предметов и поверх него слой каждого надетого. Слой — это точки, которыми кадр с предметом отличается от кадра без
него, а цвет у всех слоёв из кадра с полным набором: так тени от соседних предметов на месте, когда надето всё.

Герой даёт камеру (Rig.shot) и модели собранных пакетов, в том числе промежуточных: без предметов, с первым, с первым
и вторым и так далее, в порядке сборки.
"""
import dataclasses
import os

import numpy as np
from PIL import Image, ImageFilter

FRAME = (640, 900)          # кадр рендера; по бокам запас под руки
CANVAS = (520, 900)         # середина кадра, которую показывает окно: пропорция 276 × 478 единиц
ICON_FRAME, ICON = (420, 420), (320, 320)
YAW = {'front': 0.42, 'back': np.pi - 0.42}     # в три четверти: так видно и грудь, и бок
THRESHOLD = 10              # единиц канала: насколько точка отличается, чтобы считаться предметом
VISIBLE = 40                # точек: меньше — предмета с этой стороны не видно
DIM = np.array([20, 22, 28])    # фон окна, в который на карточке уходит всё, кроме предмета


@dataclasses.dataclass
class Rig:
    # (модель, yaw, (x, y, z), точек на см, (ширина, высота)) -> массив RGBA, float32. За альфой могут идти свои
    # каналы героя (например, материал точки): кадры doll() и icon() несут их дальше, в файлы они не попадают.
    shot: object
    height: float           # см: середина бойца по высоте
    icons: dict             # предмет -> поворот камеры на карточке, радианы
    scale: float = 3.95     # точек на см
    zoom: dict = dataclasses.field(default_factory=dict)    # предмет -> предел увеличения карточки, точек на см
    close: dict = dataclasses.field(default_factory=dict)   # предмет -> какие дыры в слое закрывать, точек
    icon_close: dict = dataclasses.field(default_factory=dict)
    one_side: tuple = ()    # парные предметы, у которых на карточке один
    solid: dict = dataclasses.field(default_factory=dict)   # предмет -> строка карточки, выше которой он весь


def with_alpha(lib, draw):
    """Кадр draw() с прозрачным фоном, RGBA float32. draw рисует холстами lib.Canvas (render.Canvas); силуэт берётся из
    глубины первого из них, поэтому сцену не приходится считать второй раз."""
    made, original = [], lib.Canvas

    class Kept(original):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            made.append(self)
    lib.Canvas = Kept
    try:
        img = draw()
    finally:
        lib.Canvas = original
    alpha = Image.fromarray(((made[0].depth > -1e8) * 255).astype('u1')).resize(img.size, Image.LANCZOS)
    return np.dstack([np.asarray(img.convert('RGB')), np.asarray(alpha)]).astype('f4')


def shoot(rig, model, yaw, center, scale, size):
    """Кадр, отражённый слева направо: рендеры проекта правосторонние, а игра левосторонняя. Без этого запах кимоно и
    всё несимметричное на бойце оказалось бы не с той стороны. Поворот берётся с обратным знаком, и боец после
    отражения смотрит туда же, куда смотрел бы без него."""
    return rig.shot(model, -yaw, center, scale, size)[:, ::-1]


def difference(a, b, close=25, blur=0.8):
    """Маска 0..1 точек, где кадры RGBA различаются; дыры меньше close закрыты: предмет совпал цветом с тем, что под
    ним, но просвечивать не должен."""
    d = np.abs(a[..., :3] - b[..., :3]).max(2) + np.abs(a[..., 3] - b[..., 3])
    m = Image.fromarray(((d > THRESHOLD) * 255).astype('u1')).filter(ImageFilter.MedianFilter(5))
    m = m.filter(ImageFilter.MaxFilter(close)).filter(ImageFilter.MinFilter(close))
    return np.asarray(m.filter(ImageFilter.GaussianBlur(blur))).astype('f4') / 255


def lift(a):
    """Рендер темнее, чем боец на арене: чуть поднять тени."""
    return np.dstack([np.clip(255 * (a[..., :3] / 255) ** .82 * 1.04, 0, 255), a[..., 3]])


def _image(a):
    return Image.fromarray(np.clip(a, 0, 255).astype('u1'), 'RGBA')


def _save_layer(a, out_dir, name):
    """Слой без пустых полей: {'file', 'at': левый верхний угол на холсте}."""
    img = _image(a)
    box = Image.fromarray((np.asarray(img)[..., 3] > 2).astype('u1') * 255).getbbox()
    img.crop(box).save(os.path.join(out_dir, name), optimize=True)
    return {'file': name, 'at': [box[0], box[1]]}


def doll(rig, models, items):
    """{сторона: (кадр без предметов, кадр со всеми, {предмет: маска})} по моделям, идущим по порядку сборки."""
    x = slice((FRAME[0] - CANVAS[0]) // 2, (FRAME[0] + CANVAS[0]) // 2)
    out = {}
    for side, yaw in YAW.items():
        shots = [shoot(rig, m, yaw, (0, 0, rig.height), rig.scale, FRAME)[:, x] for m in models]
        masks = {item: difference(a, b, rig.close.get(item, 25)) for item, a, b in zip(items, shots, shots[1:])}
        out[side] = shots[0], shots[-1], {i: m for i, m in masks.items() if (m > .5).sum() >= VISIBLE}
    return out


def icon(rig, before, after, full, item):
    """(кадр карточки, маска предмета): камера сама наводится на то, чем after отличается от before."""
    yaw = rig.icons[item]
    wide = [shoot(rig, m, yaw, (0, 0, rig.height), rig.scale, FRAME) for m in (before, after)]
    m = difference(*wide, blur=1.2) > .5
    if item in rig.one_side:
        m[:, :FRAME[0] // 2] = False
    ys, xs = np.nonzero(m)
    (x0, x1), (y0, y1) = np.percentile(xs, (.3, 99.7)), np.percentile(ys, (.3, 99.7))
    dx = ((x0 + x1) / 2 - FRAME[0] / 2) / rig.scale
    center = (dx * np.sin(yaw), -dx * np.cos(yaw), rig.height - ((y0 + y1) / 2 - FRAME[1] / 2) / rig.scale)
    scale = min(ICON_FRAME[0] * .84 / max(x1 - x0, y1 - y0) * rig.scale, rig.zoom.get(item, 14))
    bare, close, all_on = (shoot(rig, m, yaw, center, scale, ICON_FRAME) for m in (before, after, full))
    mask = difference(bare, close, rig.icon_close.get(item, 25), 1.2)
    top = rig.solid.get(item, 0)
    mask[:top] = np.maximum(mask[:top], all_on[:top, :, 3] / 255)
    return all_on, mask


def save_doll(out_dir, prefix, shots):
    """Слои бойца в файлы. shots — {сторона: (без предметов, со всеми, маски)}, уже в цветах расцветки. Возвращает
    (слои без предметов по сторонам, {предмет: {сторона: слой}})."""
    base, items = {}, {}
    for side, (bare, full, masks) in shots.items():
        base[side] = _save_layer(lift(bare), out_dir, f'{prefix}-{side}.png')
        for item, mask in masks.items():
            a = lift(full)
            a[..., 3] *= mask
            items.setdefault(item, {})[side] = _save_layer(a, out_dir, f'{prefix}-{side}-{item}.png')
    return base, items


def save_icon(out_dir, name, frame, mask):
    a = lift(frame)
    grey = a[..., :3].mean(2, keepdims=True) * .26 + DIM
    rgb = np.clip(a[..., :3] * 1.1, 0, 255) * mask[..., None] + grey * (1 - mask[..., None])
    _image(np.dstack([rgb, a[..., 3]])).resize(ICON, Image.LANCZOS).save(os.path.join(out_dir, name), optimize=True)
    return {'file': name}


def describe(looks):
    """Поле art из {расцветка: (слои без предметов, {набор: {предмет: {сторона: слой, 'icon': карточка}}})}."""
    return {'canvas': list(CANVAS), 'dolls': {p: base for p, (base, _) in looks.items()},
            'items': {p: sets for p, (_, sets) in looks.items()}}
