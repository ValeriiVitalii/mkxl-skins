"""Картинки комплекта Рейдена для окна переключателя (tools/kit_art.py).

Рендер берёт краску атласа, а расцветку Рейдена задают в основном оттенки материалов, их рендер не считает. Поэтому
кадры снимаются с родных цветов и перекрашиваются здесь по зонам, цвета подобраны по снимкам из игры. Это картинки для
выбора в окне, а не образец цвета.

Красится только ткань: какой материал в точке, кадр несёт пятым каналом (KIMONO…OTHER). Одним цветом точки ткань не
отличить: блик на коже, белок глаза и зубы такие же светлые и серые, как белое кимоно, и уходили в цвет ткани
красными пятнами на лице и руках.
"""
import os

import numpy as np

import gear_lib
import kit_art
import skin_kit

POSE = {'LeftArm': 50, 'RightArm': 50, 'LeftForeArm': 25, 'RightForeArm': 25}      # руки опущены, наручи видны
# Вид на экране, RGB: ткань; ворот и обмотки; пластины наплечников, их кант; пластины наручей и поножей, их кант.
PAINT = {'crimson': ((128, 16, 20), (40, 34, 38), (104, 86, 24), (225, 205, 70), (44, 34, 38), (190, 180, 170)),
         'violet': ((52, 47, 58), (70, 44, 98), (44, 42, 54), (96, 78, 235), (62, 40, 138), (150, 120, 240))}
CLOTH, PADS, WRAPS, AS_IS = range(4)
# Материал в точке кадра: кимоно (RA_B1_Cloth1); обмотки, ворот и пояс (Cloth2, Cloth3); кожа, глаза, капюшон, шляпа.
KIMONO, BAND, OTHER = range(3)
ZONE = {'pads': PADS, 'bracers': WRAPS, 'shins': WRAPS}     # остальные предметы во всех расцветках одни и те же


def material(name):
    return KIMONO if 'Cloth1' in name else BAND if 'Cloth' in name else OTHER


def shot(model, yaw, center, scale, size):
    """Кадр RGBA и пятым каналом материал точки. Материал снимается вторым кадром, где у каждого свой чистый цвет:
    свет меняет его яркость, но не то, какой канал старший."""
    a = kit_art.with_alpha(gear_lib, lambda: model.shot(yaw, center, scale, size=size, pose=POSE))
    flat = model.shot(yaw, center, scale, size=size, pose=POSE, flat=lambda name: tuple(np.eye(3, dtype=int)[material(name)] * 255))
    return np.dstack([a, np.asarray(flat.convert('RGB')).argmax(2)])


RIG = kit_art.Rig(shot, height=108,
                  icons={'pads': 0.5, 'bracers': 0.45, 'shins': 0.4, 'belt': 0.2, 'ofuda': 0.2, 'scorch': 0.4},
                  zoom={'ofuda': 24}, close={'scorch': 121, 'bracers': 41, 'belt': 9},
                  icon_close={'scorch': 121, 'bracers': 61}, one_side=('bracers',),
                  # Вся шляпа — предмет: опалины занимают не каждую её точку.
                  solid={'scorch': 262})


def paint(a, palette, zone):
    """Кадр shot() в расцветке, RGBA; zone — зоны точек CLOTH…AS_IS."""
    if palette == skin_kit.DEFAULT:
        return a[..., :4]
    cloth, band, plate, plate_trim, wraps, wraps_trim = (np.array(c, 'f4') for c in PAINT[palette])
    c, kind = a[..., :3], a[..., 4]
    high, low, light = c.max(2), c.min(2), c.mean(2)
    blue = (c[..., 2] > c[..., 0] * 1.18) & (light > 24)
    straw = (c[..., 0] > c[..., 2] * 1.45) & (c[..., 1] > c[..., 2] * 1.3) & (light > 60) & ~blue
    white = ((high - low) / np.maximum(high, 1) < .3) & (light > 34) & ~blue
    out = c.copy()
    # Последнее число — средняя яркость этой краски на родном кадре.
    for mask, color, was in ((white & (zone == CLOTH) & (kind == KIMONO), cloth, 205),
                             (blue & (zone == CLOTH) & (kind != OTHER), band, 60),
                             (blue & (zone == PADS), plate, 58), (straw & (zone == PADS), plate_trim, 150),
                             (blue & (zone == WRAPS), wraps, 58), (straw & (zone == WRAPS), wraps_trim, 150)):
        out[mask] = np.clip(color * (light[mask] / was)[:, None], 0, 255)
    return np.dstack([out, a[..., 3]])


def zones(masks, shape):
    out = np.full(shape, CLOTH)
    for item, mask in masks.items():
        out[mask > .5] = ZONE.get(item, AS_IS)
    return out


def build(out_dir, steps, items, palettes, set_id):
    """Картинки в out_dir, возвращает поле art. steps — пакеты {предметы: путь} на родных цветах."""
    os.makedirs(out_dir, exist_ok=True)
    models = [gear_lib.Model(steps[items[:n]]) for n in range(len(items) + 1)]
    shots = kit_art.doll(RIG, models, items)
    icons = {item: kit_art.icon(RIG, models[n], models[n + 1], models[-1], item) for n, item in enumerate(items)}
    looks = {}
    for palette in palettes:
        painted = {side: (paint(bare, palette, zones({}, bare.shape[:2])),
                          paint(full, palette, zones(masks, full.shape[:2])), masks)
                   for side, (bare, full, masks) in shots.items()}
        base, layers = kit_art.save_doll(out_dir, palette, painted)
        for item, (frame, mask) in icons.items():
            # Вне предмета кадр карточки серый, перекрашивать его незачем.
            frame = np.where(mask[..., None] > .5, paint(frame, palette, zones({item: mask}, mask.shape)), frame[..., :4])
            layers.setdefault(item, {})['icon'] = kit_art.save_icon(out_dir, f'{palette}-icon-{item}.png', frame, mask)
        looks[palette] = base, {set_id: layers}
    return kit_art.describe(looks)
