"""«Набор 1» («Друза» на плечах, каменные пояс с наколенниками, маска, щитки на спине и предплечья) поверх
готовых скинов переключателя: для каждой расцветки — свой пункт меню «Набор 1 — <расцветка>», плюс «Набор 1 — По умолчанию» на оригинальных цветах.

Скин переключателя — это патчи к оригинальным файлам игры. Файл Тремора восстанавливается из патча скина,
набор собирается поверх него (материалы и текстуры скина остаются), остальные файлы скина идут как есть.
Результат — папки для Skins/ игры в build/druza-skins/menu/. Папка игры здесь не трогается.

Запуск: ../../../../.venv/bin/python druza_skins.py
"""
import colorsys
import hashlib
import importlib
import json
import os
import shutil
import struct
from dataclasses import dataclass

import numpy as np

from donor import ROOT        # первым: добавляет корень проекта в путь импорта
import build_druza
import build_set1_belt
import make_preview
import mkx_material
import skinpatch
from druza_paint import CRYSTAL_RGB
from mkx_package import EXPORT_COUNT_OFF, EXPORT_ENTRY, EXPORT_OFFSET_OFF, Package

HERE = os.path.dirname(os.path.abspath(__file__))
DIST = os.path.join(ROOT, 'dist', 'Skins')
# превью меню — только кадры из игры на «Тренировочной арене» (правило пользователя); их снимают и кладут
# сюда другие сессии, здесь они только читаются. Нет кадров — нет превью, окно покажет заглушку
PREVIEWS = os.path.join(HERE, '..', '..', 'skins', 'previews')
BUILD = os.path.join(HERE, 'build', 'druza-skins')
CHAR = 'CHAR_Tremor_A.xxx'
HERO_ID, HERO_TITLE = 'Tremor', 'Тремор'
# название набора рабочее: пользователь назовёт его позже и добавит в набор другие вещи
SET_ID, SET_TITLE = 'set1', 'Набор 1'
DEFAULT_PALETTE, DEFAULT_TITLE = 'default', 'По умолчанию'
PLAIN_ID = f'tremor-{SET_ID}'
OWN_SUFFIXES = (f'-{SET_ID}', '-druza')      # -druza — прежние имена этих же пунктов
RETIRED = {'tremor-blood-crystal-dark'}      # пользователь убрал эту расцветку 5.12.2026
# вещи набора после «Друзы» и пояса, по порядку сборки. Предплечья последними: их краска задевает каменный
# прямоугольник предплечья, из которого остальные вещи берут камень. Свечения (glow) в наборе нет: вариант 1
# правит таблицу импортов, а с таким пакетом в Asset/ игра не запускается (см. _tables)
LAYERS = ('mask', 'back', 'arms')
MAX_SAT = 0.8          # насыщенность кристаллов не выше: у чистого цвета тени и блики сливаются


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


def finished_skins(skins_dir=DIST):
    """Расцветки Тремора, поверх которых собирается набор: без тестовых, убранных и своих же пунктов."""
    out = []
    for sid in sorted(os.listdir(skins_dir)):
        path = os.path.join(skins_dir, sid, 'skin.json')
        if not os.path.isfile(path) or '-test-' in sid or sid in RETIRED or sid.endswith(OWN_SUFFIXES):
            continue
        with open(path, encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('hero_id') == HERO_ID:
            out.append(meta)
    return out


def skin_file(skins_dir, meta, file):
    """Файл игры в том виде, в каком его ставит скин: оригинал из backup/ плюс патч, с проверкой сумм."""
    e = meta['packages'][file]
    orig = _read(os.path.join(ROOT, 'backup', file))
    if _sha(orig) != e['original_sha256']:
        raise ValueError(f'{meta["id"]}: {file} в backup/ не тот, к которому сделан патч')
    res = skinpatch.apply_patch(orig, _read(os.path.join(skins_dir, meta['id'], e['patch'])))
    if _sha(res) != e['result_sha256']:
        raise ValueError(f'{meta["id"]}: патч {file} дал не тот файл, что записан в skin.json')
    return res


def crystal_rgb(tint):
    """Цвет кристаллов «Друзы» под скин: оттенок — от MainTint кристального двойника скина, яркость — своя."""
    h, s, _ = colorsys.rgb_to_hsv(*tint[:3])
    v = max(CRYSTAL_RGB) / 255
    return np.array(colorsys.hsv_to_rgb(h, min(s, MAX_SAT), v)) * 255


@dataclass
class Variant:
    id: str
    title: str
    base: dict          # skin.json скина-основы; None — оригинальный Тремор
    crystal: np.ndarray
    base_path: str


def _materialize(skins_dir, meta, out):
    path = os.path.join(out, f'{meta["id"]}-{SET_ID}', 'base', CHAR)
    want = meta['packages'][CHAR]['result_sha256']
    if not (os.path.exists(path) and _sha(_read(path)) == want):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(skin_file(skins_dir, meta, CHAR))
    return path


def variants(skins_dir=DIST, out=BUILD):
    res = [Variant(PLAIN_ID, f'{SET_TITLE} — {DEFAULT_TITLE}', None, np.asarray(CRYSTAL_RGB, 'f8'), build_druza.SRC)]
    for meta in finished_skins(skins_dir):
        path = _materialize(skins_dir, meta, out)
        tint = mkx_material.vector_params(Package.load(path), 'Tremor_CrystalMimic_MIC')['MainTint']
        res.append(Variant(f'{meta["id"]}-{SET_ID}', f'{SET_TITLE} — {meta["title"]}', meta, crystal_rgb(tint), path))
    return res


def layer_build(key):
    """build(out, base) вещи набора: у одних она в build_set1_<ключ>.py, у других прямо в set1_<ключ>.py."""
    for name in (f'build_set1_{key}', f'set1_{key}'):
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:
                raise
            continue
        if hasattr(module, 'build'):
            return module.build
    raise LookupError(f'нет сборки вещи {key}')


def build_variant(v, out=BUILD):
    """Пакет пункта набора: «Друза» на основе v, пояс, затем вещи LAYERS. Этапы druza/ и belt/ остаются рядом:
    от них собираются и проверяются по отдельности следующие вещи; остальные промежуточные пакеты удаляются."""
    root = os.path.join(out, v.id)
    druza = build_druza.main(os.path.join(root, 'druza', CHAR), base=v.base_path, crystal_rgb=v.crystal)
    path = build_set1_belt.build(os.path.join(root, 'belt', CHAR), base=druza)
    steps = os.path.join(root, 'steps')
    for key in LAYERS[:-1]:
        path = layer_build(key)(os.path.join(steps, key, CHAR), path)
    path = layer_build(LAYERS[-1])(os.path.join(root, CHAR), path)
    shutil.rmtree(steps)
    return path


def _tables(path):
    """Сводка и таблицы имён, импортов и экспортов пакета: в файле они идут подряд с начала распакованных данных.

    Пакет, у которого они отличаются от оригинала, игра читает в бою (скин, поставленный в запущенную игру,
    работает), но при следующем запуске падает до первого кадра с «проверьте целостность кеша» и не
    запускается, пока файл лежит в Asset/. Проверено 6.12.2026 на правке одной записи импорта."""
    p = Package.load(path)
    count = struct.unpack_from('<I', p.data, EXPORT_COUNT_OFF)[0]
    offset = struct.unpack_from('<Q', p.data, EXPORT_OFFSET_OFF)[0]
    return bytes(p.data[:offset + count * EXPORT_ENTRY.size])


def pack(out_dir, skin_id, title, char_path, base=None, skins_dir=DIST, previews_dir=PREVIEWS,
         palette=None, palette_title=None):
    """Папка скина для переключателя (skin.json формата 1): файл Тремора — из char_path, остальные — из base.

    palette, palette_title — расцветка для skin.json (нужны тестовым пунктам set1_tests); без них — расцветка
    скина base или «По умолчанию»."""
    orig, res = _read(os.path.join(ROOT, 'backup', CHAR)), _read(char_path)
    if len(res) != len(orig):
        raise ValueError(f'{char_path}: {len(res)} байт, а оригинал {len(orig)}')
    if _tables(char_path) != _tables(os.path.join(ROOT, 'backup', CHAR)):
        raise ValueError(f'{char_path}: изменены сводка или таблицы имён, импортов, экспортов — с таким пакетом '
                         'игра не запустится')
    patch = skinpatch.make_patch(orig, res)
    if skinpatch.apply_patch(orig, patch) != res:
        raise ValueError('патч не воспроизводит собранный файл')
    os.makedirs(out_dir, exist_ok=True)
    packages = {CHAR: {'size': len(orig), 'original_sha256': _sha(orig), 'result_sha256': _sha(res),
                       'patch': 'CHAR_Tremor_A.patch'}}
    with open(os.path.join(out_dir, packages[CHAR]['patch']), 'wb') as f:
        f.write(patch)
    for file, e in (base or {}).get('packages', {}).items():
        if file != CHAR:
            shutil.copyfile(os.path.join(skins_dir, base['id'], e['patch']), os.path.join(out_dir, e['patch']))
            packages[file] = dict(e)
    for name in make_preview.NAMES:
        frame, dst = os.path.join(previews_dir, skin_id, name), os.path.join(out_dir, name)
        if os.path.isfile(frame):
            shutil.copyfile(frame, dst)
        elif os.path.exists(dst):
            os.remove(dst)
    if palette is None:
        palette, palette_title = (base['id'], base['title']) if base else (DEFAULT_PALETTE, DEFAULT_TITLE)
    meta = {'format': 1, 'id': skin_id, 'title': title, 'hero_id': HERO_ID, 'hero_title': HERO_TITLE,
            'set': SET_ID, 'set_title': SET_TITLE, 'palette': palette, 'palette_title': palette_title,
            'packages': packages}
    # skin.json — последним: переключатель читает папку, как только в ней появляется описание
    with open(os.path.join(out_dir, 'skin.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def build_all(skins_dir=DIST, out=BUILD):
    menu = []
    for v in variants(skins_dir, out):
        char = build_variant(v, out)
        d = os.path.join(out, 'menu', v.id)
        pack(d, v.id, v.title, char, base=v.base, skins_dir=skins_dir)
        print(f'{v.title}: {d}')
        menu.append(d)
    return menu


if __name__ == '__main__':
    build_all()
