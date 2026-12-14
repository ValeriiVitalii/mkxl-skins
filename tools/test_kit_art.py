import os

import numpy as np
import pytest
from PIL import Image

import kit_art
import skin_kit

ITEMS = {'chest': ((-20, 20), (0, 20), (120, 150), 'front'), 'arm': ((20, 40), (30, 50), (80, 120), None)}


def shot(worn, yaw, center, scale, size):
    """Боец-столбик 60 × 200 см и предметы-коробки на нём. Правосторонний, как рендеры проекта: спереди +Y справа."""
    out = np.zeros((size[1], size[0], 4), 'f4')
    out[..., :3] = 20
    sign = 1 if np.cos(yaw) > 0 else -1

    def box(y, z, color):
        x0, x1 = sorted(size[0] / 2 + (sign * v - center[1] * sign) * scale for v in y)
        y0, y1 = sorted(size[1] / 2 - (v - center[2]) * scale for v in z)
        out[max(0, round(y0)):max(0, round(y1)), max(0, round(x0)):max(0, round(x1))] = (*color, 255)
    box((-30, 30), (0, 200), (90, 90, 90))
    for item in worn:
        y, _, z, only = ITEMS[item]
        if only is None or (only == 'front') == (sign > 0):
            box(y, z, (200, 60, 60) if item == 'chest' else (60, 60, 200))
    return out


@pytest.fixture
def rig():
    return kit_art.Rig(shot, height=108, icons={'chest': 0.0, 'arm': 0.0})


def test_layers_put_back_together_are_the_dressed_fighter(tmp_path, rig):
    shots = kit_art.doll(rig, [(), ('chest',), ('chest', 'arm')], ['chest', 'arm'])
    base, items = kit_art.save_doll(str(tmp_path), 'red', shots)
    canvas = Image.new('RGBA', kit_art.CANVAS)
    for layer in (base['front'], items['chest']['front'], items['arm']['front']):
        img = Image.open(tmp_path / layer['file'])
        canvas.alpha_composite(img, tuple(layer['at']))
        assert img.size != kit_art.CANVAS       # пустые поля в файл не идут
    want = kit_art.lift(shots['front'][1])
    assert np.abs(np.asarray(canvas).astype(int) - want.astype(int))[..., :3].max(2)[want[..., 3] > 250].mean() < 2


def test_item_hidden_by_the_body_has_no_layer_on_that_side(tmp_path, rig):
    _, items = kit_art.save_doll(str(tmp_path), 'red', kit_art.doll(rig, [(), ('chest',), ('chest', 'arm')],
                                                                    ['chest', 'arm']))
    assert set(items['chest']) == {'front'} and set(items['arm']) == {'front', 'back'}


def test_fighter_is_mirrored_like_in_the_game(tmp_path, rig):
    """Предмет на стороне +Y рендер рисует справа, игра — слева."""
    _, items = kit_art.save_doll(str(tmp_path), 'red', kit_art.doll(rig, [(), ('arm',)], ['arm']))

    def middle(layer):
        return layer['at'][0] + Image.open(tmp_path / layer['file']).width / 2
    assert middle(items['arm']['front']) < kit_art.CANVAS[0] / 2 < middle(items['arm']['back'])


def test_layer_names_its_file_and_place_only(tmp_path, rig):
    _, items = kit_art.save_doll(str(tmp_path), 'red', kit_art.doll(rig, [(), ('arm',)], ['arm']))
    assert set(items['arm']['front']) == {'file', 'at'}


def test_extra_channels_of_the_hero_ride_along_and_stay_out_of_the_files(tmp_path):
    def tagged(worn, yaw, center, scale, size):
        a = shot(worn, yaw, center, scale, size)
        return np.dstack([a, (a[..., 0] > 100) * 7])
    rig = kit_art.Rig(tagged, height=108, icons={'chest': 0.0, 'arm': 0.0})
    shots = kit_art.doll(rig, [(), ('chest',), ('chest', 'arm')], ['chest', 'arm'])
    bare, full, _ = shots['front']
    assert bare.shape[2] == 5 and set(np.unique(full[..., 4])) == {0, 7}
    base, items = kit_art.save_doll(str(tmp_path), 'red', shots)
    frame, mask = kit_art.icon(rig, (), ('chest',), ('chest', 'arm'), 'chest')
    assert frame.shape[2] == 5
    kit_art.save_icon(str(tmp_path), 'icon.png', frame, mask)
    for name in (base['front']['file'], items['chest']['front']['file'], 'icon.png'):
        assert Image.open(tmp_path / name).mode == 'RGBA'


def test_icon_finds_its_item(tmp_path, rig):
    frame, mask = kit_art.icon(rig, (), ('arm',), ('chest', 'arm'), 'arm')
    ys, xs = np.nonzero(mask > .5)
    assert abs(xs.mean() - 210) < 12 and abs(ys.mean() - 210) < 12
    entry = kit_art.save_icon(str(tmp_path), 'red-arm.png', frame, mask)
    img = np.asarray(Image.open(tmp_path / entry['file'])).astype(int)
    assert img.shape == (*kit_art.ICON, 4)
    assert img[160, 160, 2] > 180 and img[160, 4:30, 2].max() < 80      # сам предмет яркий, боец вокруг притушен


def test_art_names_every_file_for_the_kit(tmp_path, rig):
    base, items = kit_art.save_doll(str(tmp_path), 'red', kit_art.doll(rig, [(), ('arm',)], ['arm']))
    items['arm']['icon'] = kit_art.save_icon(str(tmp_path), 'red-icon-arm.png', *kit_art.icon(rig, (), ('arm',), ('arm',), 'arm'))
    art = kit_art.describe({'red': (base, {'set1': items})})
    assert skin_kit.art_files(art) == set(os.listdir(tmp_path))
    assert art['canvas'] == [520, 900] and art['items']['red']['set1']['arm']['front']['file'] == 'red-front-arm.png'


def test_alpha_is_the_silhouette_of_the_first_canvas():
    class Canvas:
        def __init__(self, depth):
            self.depth = np.full((20, 10), depth, 'f4')
            self.depth[:10] = -1e9

    class Lib:
        pass
    Lib.Canvas = Canvas

    def draw():
        Lib.Canvas(0)
        Lib.Canvas(-1e9)        # второй холст — свечение, силуэта в нём нет
        return Image.new('RGB', (10, 20), (1, 2, 3))
    got = kit_art.with_alpha(Lib, draw)
    assert Lib.Canvas is Canvas
    assert got[2, 5].tolist() == [1, 2, 3, 0] and got[17, 5].tolist() == [1, 2, 3, 255]
