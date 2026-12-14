"""Картинки комплекта Тремора для окна переключателя (tools/kit_art.py). Его расцветки лежат в самом атласе, поэтому
кадры снимаются с пакетов каждой расцветки, без перекраски."""
import os

import ideas_lib
import kit_art
import mkx_texture
from mkx_package import Package

ARMS_DOWN = 42      # градусов: в позе привязки руки разведены и не влезают в кадр
RIG = kit_art.Rig(lambda model, yaw, center, scale, size: kit_art.with_alpha(
                      ideas_lib, lambda: model.shot(yaw, center, scale, size=size)),
                  height=112, icons={'druza': 0.45, 'belt': 0.35, 'mask': 0.55, 'back': 2.69, 'arms': 0.5},
                  one_side=('arms',))


def ensure_eyes():
    """Текстура глаз, которую ideas_lib ждёт в tools/out/: в чистой копии репозитория её там нет."""
    name = 'Tremor_A_EyesMouth_Diff'
    path = os.path.join(ideas_lib.ROOT, 'out', name + '.png')
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pkg = Package.load(os.path.join(ideas_lib.ROOT, 'backup', 'CHAR_Tremor_A.xxx'))
    mkx_texture.decode_mip(pkg, mkx_texture.read_texture(pkg, name).mips[0]).save(path)


def build(out_dir, steps, items, palettes, set_id):
    """Картинки в out_dir, возвращает поле art. steps — пакеты {(расцветка, предметы): путь}."""
    os.makedirs(out_dir, exist_ok=True)
    ensure_eyes()
    looks = {}
    for palette in palettes:
        models = [ideas_lib.Model(steps[palette, items[:n]]).pose(ARMS_DOWN) for n in range(len(items) + 1)]
        base, layers = kit_art.save_doll(out_dir, palette, kit_art.doll(RIG, models, items))
        for n, item in enumerate(items):
            shot = kit_art.icon(RIG, models[n], models[n + 1], models[-1], item)
            layers.setdefault(item, {})['icon'] = kit_art.save_icon(out_dir, f'{palette}-icon-{item}.png', *shot)
        looks[palette] = base, {set_id: layers}
    return kit_art.describe(looks)
