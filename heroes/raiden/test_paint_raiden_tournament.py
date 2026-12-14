import colorsys
import dataclasses
import json
import os
import struct

import numpy as np
import pytest

import mkx_dxbc
import mkx_hvs
import mkx_material as mm
import mkx_particles
import mkx_texture
import paint_raiden_tournament as r
import skinpatch
from mkx_package import Package

CHAR = os.path.join(r.BACKUP, 'CHAR_Raiden_B.xxx')
COPY = {n: os.path.join(r.BACKUP, n + '.xxx') for n in r.COPIES}
SCRIPT = os.path.join(r.BACKUP, 'Char_Raiden_B_ScriptAssets.xxx')
TRAIT = {n: os.path.join(r.BACKUP, n + '.xxx') for n in r.PAINTERS if n.startswith('TRAIT_')}
CRIMSON, VIOLET = r.SKINS['crimson'], r.SKINS['violet']
# «Лиловая буря» с одинаковыми поясом и наплечниками у обоих игроков.
SAME_VIOLET = dataclasses.replace(VIOLET, option_pads=None, option_belt=None)
# Системы и таблицы цвета частиц со светом.
TABLES = {'TRAIT_Raiden1_ScriptAssets': (25, 85), 'TRAIT_Raiden2_ScriptAssets': (11, 30),
          'TRAIT_Raiden3_ScriptAssets': (17, 58)}


def screen(tint, lit, desaturate):
    """Модель, по которой подобраны оттенки: освещённая часть зоны = оттенок × (обесцвеченная) текстура."""
    base = r.lin(lit)
    if desaturate:
        base = np.full(3, base @ r.LUMA)
    return r.srgb(base * np.array(tint[:3]))


def test_model_reproduces_the_original_option():
    # Option оригинала: обмотки (1.5, 0.1, 0.1) с обесцвечиванием, в игре (60, 20, 21); кимоно 0.349 — (115, 123, 130).
    assert np.allclose(screen((1.5, 0.1, 0.1), r.LIT['wraps'], True), (60, 20, 21), atol=4)
    assert np.allclose(screen((0.349,) * 3, r.LIT['kimono'], False), (115, 123, 130), atol=8)


@pytest.mark.parametrize('skin', [CRIMSON, VIOLET], ids=lambda s: s.id)
def test_tints_give_the_sheet_colors(skin):
    plan = r.costume_plan(skin)
    # Кимоно — слой ALTERNATE, наплечники набора — PRIMARY той же ткани (Pmsk.B, проба 10.12.2026).
    # Наплечники краской атласа (pads_paint) слой не красит: test_pads_paint_hands_the_atlas_through_the_layer.
    pads = [] if skin.pads_paint else [('RA_B1_Cloth1_MIC', 'PRIMARY', skin.pads, 'pads', True),
                                       ('RA_B1_Cloth1_AP_MIC', 'PRIMARY', skin.pads, 'pads', True)]
    cases = [('RA_B1_Cloth1_MIC', 'ALTERNATE', skin.main['kimono'], 'kimono', False),
             ('RA_B1_Cloth1_AP_MIC', 'ALTERNATE', skin.option['kimono'], 'kimono', False),
             *pads,
             ('RA_B1_Cloth2_MIC', 'PRIMARY', skin.main['wraps'], 'wraps', True),
             ('RA_B1_Cloth2_AP_MIC', 'PRIMARY', skin.option['wraps'], 'wraps', True),
             ('RA_B1_Cloth3_MIC', 'PRIMARY', skin.band, 'band', True),
             ('RA_B1_Leather_MIC', 'PRIMARY', skin.hood, 'hood', True)]
    for mic, layer, target, zone, desat in cases:
        want = r.lin(target) ** (1 / 2.2) * 255
        got = np.array(plan[mic][f'{layer}_AlbedoTint'][:3]) / np.array(skin.gain.get(mic, (1, 1, 1)))
        assert np.allclose(screen(got, r.LIT[zone], desat), want, atol=1.5), (mic, layer)
        assert (plan[mic].get(f'{layer}_AlbedoTintDesaturate') == 1.0) == desat, (mic, layer)
    for mic in ('RA_B1_Cloth3_MIC', 'RA_B1_Leather_MIC'):
        assert plan[mic]['ALTERNATE_AlbedoTint'] == plan[mic]['PRIMARY_AlbedoTint']


def test_pads_are_rope_straw_or_night_and_lightning():
    # Решения пользователя: 10.12.2026 — солома жгута в обеих расцветках, 11.12.2026 — у «Лиловой бури» «ночь +
    # молния» краской атласа, 14.12.2026 — у её второго игрока пояс и наплечники «Аметист».
    assert (CRIMSON.pads, CRIMSON.pads_paint) == ('#484126', None)
    assert VIOLET.pads_paint == ('#26252c', '#5538c4')
    assert (VIOLET.option_pads, VIOLET.option_belt) == ('#302545', '#322154')
    assert (CRIMSON.option_pads, CRIMSON.option_belt) == (None, None)
    for skin in (CRIMSON, SAME_VIOLET):
        plan = r.costume_plan(skin)
        assert plan['RA_B1_Cloth1_MIC']['PRIMARY_AlbedoTint'] == plan['RA_B1_Cloth1_AP_MIC']['PRIMARY_AlbedoTint']


def test_pads_paint_hands_the_atlas_through_the_layer():
    plan, plain = r.costume_plan(SAME_VIOLET), r.costume_plan(dataclasses.replace(SAME_VIOLET, pads_paint=None))
    for mic in ('RA_B1_Cloth1_MIC', 'RA_B1_Cloth1_AP_MIC'):
        assert plan[mic]['PRIMARY_AlbedoTint'] == (1.0, 1.0, 1.0, 1.0)
        assert plan[mic]['PRIMARY_AlbedoTintDesaturate'] == 0.0
        assert plan[mic]['ALTERNATE_AlbedoTint'] == plain[mic]['ALTERNATE_AlbedoTint']
    assert {k: v for k, v in plan.items() if 'Cloth1' not in k} == {k: v for k, v in plain.items() if 'Cloth1' not in k}


def test_frame_look_of_the_old_pads_is_their_old_albedo():
    # Через свет кадра 17 вид прежней пластины переводится обратно в альбедо, с которым она была снята.
    albedo = r.lin(r.PADS_SCREEN) / r.pads_light()
    assert albedo @ r.LUMA == pytest.approx(r.lin(r.PADS_ALBEDO) @ r.LUMA)


def test_pads_paint_splits_plates_from_the_trim_and_keeps_the_shading():
    navy, straw = np.array([36, 44, 64.]), np.array([155, 140, 81.])
    shade = 0.5 ** (1 / 2.2)                       # вдвое темнее в линейном свете
    rgb = np.array([navy] * 6 + [navy * shade] + [straw] * 4 + [straw * shade] + [(navy + straw) / 2])
    plate, kant = r.lin('#26252c'), r.lin('#5538c4')
    out = r.pads_paint_rgb(rgb, plate, kant).astype('f8')
    assert np.allclose(out[0], r.srgb(plate), atol=1)
    assert np.allclose(out[7], r.srgb(kant), atol=1)
    assert np.allclose(r.lin(out[6]), plate / 2, rtol=0.08)
    assert np.allclose(r.lin(out[11]), kant / 2, rtol=0.08)
    mid = r.lin(out[12])
    assert (mid > np.minimum(r.lin(out[0]), r.lin(out[7])) - 1e-3).all() and (mid < np.maximum(r.lin(out[0]), r.lin(out[7])) + 1e-3).all()
    with pytest.raises(ValueError, match='не делятся'):
        r.pads_paint_rgb(np.array([navy] * 3), plate, kant)


def test_pads_paint_needs_the_gear_package():
    with pytest.raises(ValueError, match='нет наплечников'):
        r.repaint_pads(Package.load(CHAR), ('#26252c', '#5538c4'))


def test_costume_layers_follow_the_mask():
    rgb, red, blue = r.lin('#484126'), (2.0, 0.0, 0.0, 1.0), (0.0, 0.0, 3.0, 1.0)
    grey = rgb @ r.SHADER_LUMA
    out = r.costume_layers([rgb] * 5, np.array([0, 0.25, 0.5, 0.75, 1]), red, blue, (1.0, 1.0))
    assert np.allclose(out[0], (2 * grey, 0, 0)) and np.allclose(out[2], rgb) and np.allclose(out[4], (0, 0, 3 * grey))
    assert np.allclose(out[1], (out[0] + out[2]) / 2) and np.allclose(out[3], (out[2] + out[4]) / 2)
    assert np.allclose(r.costume_layers(rgb, 0, red, blue, (0.0, 0.0)), (2 * rgb[0], 0, 0))


SILVER = dataclasses.replace(SAME_VIOLET, pads_paint=None, option_belt='#43434d')


def test_option_pads_tint_only_the_second_player():
    skin = dataclasses.replace(SAME_VIOLET, option_pads='#303137')
    plan, plain = r.costume_plan(skin), r.costume_plan(SAME_VIOLET)
    got = plan.pop('RA_B1_Cloth1_AP_MIC')
    was = plain.pop('RA_B1_Cloth1_AP_MIC')
    assert plan == plain and got['ALTERNATE_AlbedoTint'] == was['ALTERNATE_AlbedoTint']
    plate = r.costume_layers(r.lin(VIOLET.pads_paint[0]), 0, got['PRIMARY_AlbedoTint'], got['ALTERNATE_AlbedoTint'],
                             (got['PRIMARY_AlbedoTintDesaturate'], 0.0))
    assert np.allclose(r.srgb(plate), (0x30, 0x31, 0x37), atol=1)
    with pytest.raises(ValueError, match='option_pads'):
        r.costume_plan(dataclasses.replace(skin, pads_paint=None))


def belt_look(pkg, option):
    """{деталь: (альбедо точек, параметры слоя)} по формуле шейдера и материалу в слоте меша."""
    gl = r._gear_lib()
    tex = gl.read_textures(pkg, ['Raiden_B_DIFF', 'Raiden_B_Pmsk'])
    diff, pmsk = (np.asarray(tex[n].convert('RGBA')) for n in ('Raiden_B_DIFF', 'Raiden_B_Pmsk'))
    body = gl.Edit.load(pkg, gl.BODY)
    materials = next(t for t in body.mesh.tags if t.name == 'Materials')
    names = {e.name for e in pkg.exports}
    original = np.asarray(gl.read_textures(Package.load(CHAR), ['Raiden_B_Pmsk'])['Raiden_B_Pmsk'].convert('RGBA'))
    parts = dict(zip(('rope', 'collar'), r.belt_parts(body, original[..., 2])))
    masks = {i: gl.texel_mask(body.UV[:, :2], body.tris[gl.section_rows(body, i)], diff.shape[0]) for i in (0, 1)}
    out = {}
    for part, slot, mask in (('kimono', 0, masks[0]), ('wraps', 1, masks[1]), ('rope', 3, parts['rope']),
                             ('collar', 3, parts['collar'])):
        mic = pkg.exports[struct.unpack_from('<i', pkg.data, materials.value + 4 + 4 * slot)[0] - 1].name
        if option and mic.replace('_MIC', '_AP_MIC') in names:
            mic = mic.replace('_MIC', '_AP_MIC')
        vectors, scalars = mm.vector_params(pkg, mic), mm.scalar_params(pkg, mic)
        color = r.costume_layers(
            r._from_srgb(diff[mask][:, :3]), pmsk[mask][:, 2] / 255,
            *(vectors.get(f'{k}_AlbedoTint', (1, 1, 1, 1)) for k in ('PRIMARY', 'ALTERNATE')),
            [scalars.get(f'{k}_AlbedoTintDesaturate', 0.0) for k in ('PRIMARY', 'ALTERNATE')])
        layer = 'ALTERNATE' if np.median(pmsk[mask][:, 3]) > 127 else 'PRIMARY'
        weave = mm._param_slots(pkg, mic, 'TextureParameterValues')[f'{layer}_DetailNormalMap']
        params = {k: round(scalars.get(f'{layer}_{k}', r.COSTUME_DEFAULTS.get(f'ALTERNATE_{k}', 0.0)), 4)
                  for k in r.BELT_LAYER}
        out[part] = (r._to_srgb(color).astype(int), dict(
            params, weave=struct.unpack_from('<i', pkg.data, weave)[0],
            shade=tuple(vectors.get(f'{layer}_Detail_Tint', (1, 1, 1, 1)))))
    return out


@pytest.fixture(scope='module')
def belts():
    out = []
    for skin in (dataclasses.replace(SILVER, option_belt=None), SILVER):
        pkg = Package.load(CHAR)
        r.paint_char(pkg, skin)
        out.append(pkg)
    return out


@pytest.mark.parametrize('option', [False, True], ids=['основная', 'option'])
def test_split_belt_recolours_only_the_rope_of_the_second_player(belts, option):
    before, after = (belt_look(pkg, option) for pkg in belts)
    for part in ('kimono', 'wraps', 'collar') + (() if option else ('rope',)):
        off = np.abs(after[part][0] - before[part][0]).max(1)
        assert np.median(off) <= 1 and (off > 8).mean() < 0.02, part
        assert after[part][1] == before[part][1], part     # блеск и рисунок ткани прежние
    assert after['rope'][1] == before['rope'][1]
    if option:
        rope = after['rope'][0]
        assert (np.ptp(rope[:, :2], axis=1) <= 2).all() and (rope[:, 2] >= rope[:, 0]).all()   # серый с синевой
        old = r.lin(before['rope'][0]) @ r.SHADER_LUMA
        want = old[:, None] * r.lin(SILVER.option_belt) / (r.lin(r.ROPE) @ r.SHADER_LUMA)
        assert np.abs(rope - [r.srgb(c) for c in want]).max() <= 6


def test_split_belt_leaves_the_kimono_clean_next_to_the_collar(belts):
    """Краска кимоно белая: B меньше 255 из общего блока сжатия дал бы на нём светлые точки."""
    before, after = (belt_look(pkg, False)['kimono'][0].max(1) for pkg in belts)
    assert (after > before + 8).sum() <= 40


def test_split_belt_changes_the_slot_like_the_game_does(belts):
    pkg = belts[1]
    body = r._gear_lib().Edit.load(pkg, 'Raiden_B')
    materials = next(t for t in body.mesh.tags if t.name == 'Materials')
    refs = struct.unpack_from('<8i', pkg.data, materials.value + 4)
    assert refs[r.BELT_SLOT] == refs[1] == mm.object_ref(pkg, 'RA_B1_Cloth2_MIC')
    assert [x.material for x in body.mesh.sections] == [0, 1, 2, 3, 4, 7, 5, 6]
    extra = changed_exports(pkg)[0] - changed_exports(belts[0])[0]
    assert extra == {('Raiden_B', 'SkeletalMesh'), ('Raiden_B_DIFF', 'Texture2D'), ('Raiden_B_Pmsk', 'Texture2D')}


def test_belt_layer_is_the_layer_the_belt_had():
    have = mm.scalar_params(Package.load(CHAR), 'RA_B1_Cloth3_MIC')
    assert {k: round(have.get(f'PRIMARY_{k}', 0.0), 4) for k in r.BELT_LAYER} == r.BELT_LAYER


def test_gain_corrects_only_its_material():
    plan, plain = r.costume_plan(CRIMSON), r.costume_plan(dataclasses.replace(CRIMSON, gain={}))
    assert plan['RA_B1_Cloth2_AP_MIC']['PRIMARY_AlbedoTint'][:3] == pytest.approx(
        [c * g for c, g in zip(plain['RA_B1_Cloth2_AP_MIC']['PRIMARY_AlbedoTint'][:3], (0.68, 0.56, 0.47))], abs=1e-4)
    assert {k: v for k, v in plan.items() if k != 'RA_B1_Cloth2_AP_MIC'} == {
        k: v for k, v in plain.items() if k != 'RA_B1_Cloth2_AP_MIC'}


def changed_exports(pkg):
    a, b = np.frombuffer(pkg._orig, np.uint8), np.frombuffer(bytes(pkg.data), np.uint8)
    diff = np.flatnonzero(a != b)
    out = set()
    for e in pkg.exports:
        lo, hi = np.searchsorted(diff, [e.offset, e.offset + e.size])
        if hi > lo:
            out.add((e.name, e.class_name))
    return out, len(diff)


CRIMSON_EDGE = dataclasses.replace(CRIMSON, edge=True)


@pytest.fixture(scope='module')
def char_crimson():
    pkg = Package.load(CHAR)
    report = r.paint_char(pkg, CRIMSON_EDGE)
    return pkg, report


def test_char_costume_params(char_crimson):
    pkg, _ = char_crimson
    for mic, values in r.costume_plan(CRIMSON).items():
        vec, sca = mm.vector_params(pkg, mic), mm.scalar_params(pkg, mic)
        for k, v in values.items():
            got = sca[k] if isinstance(v, float) else vec[k]
            assert got == pytest.approx(v, rel=1e-6), (mic, k)
    orig = Package.load(CHAR)
    # Убраны только скаляры, равные умолчанию базового материала, и разрешённые ROOM; остальные на месте.
    for mic in r.costume_plan(CRIMSON):
        before, after = mm.scalar_params(orig, mic), mm.scalar_params(pkg, mic)
        for k, v in before.items():
            if k in after:
                assert after[k] == v or 'Desaturate' in k
            elif k not in r.ROOM.get(mic, ()):
                assert r.COSTUME_DEFAULTS[k] == pytest.approx(v)
        assert mm.get_object_refs(pkg, mic, 'Parent') == mm.get_object_refs(orig, mic, 'Parent')
    assert 'PRIMARY_DetailNormal_Tiling' not in mm.scalar_params(pkg, 'RA_B1_Cloth1_MIC')
    # Пояс: места хватило на GUID всем добавленным, кроме переименованного обесцвечивания ALTERNATE (оно всегда без
    # GUID); у капюшона места меньше, и GUID сняты со всех четырёх.
    assert guids(pkg, 'RA_B1_Cloth3_MIC') == {'PRIMARY_AlbedoTint': True, 'ALTERNATE_AlbedoTint': True,
                                              'PRIMARY_AlbedoTintDesaturate': True,
                                              'ALTERNATE_AlbedoTintDesaturate': False}
    assert not any(guids(pkg, 'RA_B1_Leather_MIC').values())


def guids(pkg, mic):
    """Добавленные оттенки и обесцвечивания MIC -> есть ли у элемента ExpressionGUID."""
    out = {}
    for s in mm._tag_list(pkg, pkg.export(mic).offset)[0]:
        if s.name not in ('VectorParameterValues', 'ScalarParameterValues'):
            continue
        q = s.value + 4
        for _ in range(struct.unpack_from('<i', pkg.data, s.value)[0]):
            tags, q = mm._tag_list(pkg, q)
            names = [t.name for t in tags]
            name = mm._name(pkg, tags[names.index('ParameterName')].value)
            if 'AlbedoTint' in name:
                out[name] = 'ExpressionGUID' in names
    return out


def test_char_changes_stay_in_place(char_crimson):
    pkg, _ = char_crimson
    exports, _ = changed_exports(pkg)
    mics = set(r.costume_plan(CRIMSON)) | set(r.EYES)
    for name, cls in exports:
        assert name in mics or cls in ('Material', 'MaterialExpressionVectorParameter'), name
    assert r.first_change(pkg) >= mkx_hvs.editable_from(pkg)
    assert len(pkg.data) == len(pkg._orig)


def test_char_edge_color_and_eyes(char_crimson):
    pkg, report = char_crimson
    assert f'FX_EdgeColor {r.edge_color(CRIMSON)}: хвостов 38, выражений 38' in report
    assert r.edge_color(CRIMSON) == pytest.approx((1.7, 0.102, 0.102, 0.0), abs=1e-3)
    red = r.lightning_rgb(CRIMSON)
    slots = [r.vector_slots(pkg, e).get('EmissiveColor') for e in pkg.exports if e.name in r.EYES]
    slots = [s for s in slots if s is not None]
    assert len(slots) == 4  # у одной из пяти копий своего EmissiveColor нет
    for slot in slots:
        got = mm.COLOR.unpack_from(pkg.data, slot)
        assert got[:3] == pytest.approx(tuple(2.0 * c for c in red))
    with pytest.raises(ValueError, match='FX_EdgeColor'):  # покраска поверх покраски
        r.patch_edge_color(pkg, r.edge_color(VIOLET))


def hue_of(skin, gamma=False):
    """Оттенок молний: линейный — для частиц и свечений, в гамме — для текстур."""
    rgb = r.lin(skin.lightning) ** (1 / 2.2) if gamma else r.lightning_rgb(skin)
    h, _, _ = colorsys.rgb_to_hsv(*rgb)
    return h * 360


def off_target(h, skin, gamma=False):
    """Оттенок в синем диапазоне оригинала, но не оттенок молний скина (лиловый сам лежит в этом диапазоне)."""
    want = hue_of(skin, gamma)
    return r.BLUE[0] <= h <= r.BLUE[1] and min(abs(h - want), 360 - abs(h - want)) > 6


def blue_samples(pkg, skin=None, on_target=None):
    """Синие отсчёты во всех таблицах частиц и их света; on_target собирает перекрашенные."""
    found = 0
    for s in sorted({e.name for e in pkg.exports if e.class_name == 'ParticleSystem'}):
        for t in mkx_particles.color_tables(pkg, s, lights=True):
            vals = struct.unpack_from(f'<{t.count}f', pkg.data, t.offset)
            for i in range(2, t.count, 3):
                rgb = vals[i:i + 3]
                peak = max(rgb)
                if peak > 1e-6:
                    h, sat, _ = colorsys.rgb_to_hsv(*(c / peak for c in rgb))
                    found += sat >= 0.1 and (off_target(h * 360, skin) if skin else r.BLUE[0] <= h * 360 <= r.BLUE[1])
                    if on_target is not None and sat >= 0.5:
                        on_target.append(h * 360)
    return found


def blue_share(pkg, name, skin):
    img = mkx_texture.decode_mip(pkg, mkx_texture.read_texture(pkg, name).mips[0])
    hsv = np.asarray(img.convert('RGB').convert('HSV')).astype(float)
    off = np.vectorize(lambda h: off_target(h, skin, gamma=True))(hsv[..., 0] * 360 / 255)
    # У почти чёрных точек оттенок задаёт шум сжатия BC7, на экране их цвета не видно.
    return float((off & (hsv[..., 1] > 20) & (hsv[..., 2] > 24)).mean())


def test_script_lightning_is_red_and_masks_untouched():
    pkg = Package.load(SCRIPT)
    assert blue_samples(pkg) > 2000
    r.paint_script(pkg, CRIMSON)
    hues = []
    assert blue_samples(pkg, CRIMSON, hues) == 0
    assert hues and all(min(h, 360 - h) < 3 for h in hues)  # насыщенные цвета — красные
    for t in r.TEXTURES:
        assert blue_share(pkg, t, CRIMSON) < 0.02, t
    exports, _ = changed_exports(pkg)
    assert not [n for n, _ in exports if n.endswith('_Pmsk')]
    glow = mm.vector_params(pkg, r.HAT_GLOW[0])[r.HAT_GLOW[1]]
    assert glow[:3] == pytest.approx(r.lightning_rgb(CRIMSON))
    assert r.first_change(pkg) >= mkx_hvs.editable_from(pkg)


def test_fx_lights_recolored():
    pkg = Package.load(SCRIPT)
    lights = [t for s in {e.name for e in pkg.exports if e.class_name == 'ParticleSystem'}
              for t in mkx_particles.color_tables(pkg, s, lights=True) if t.module_class == 'ParticleModuleFXLight']
    assert len(lights) == 12
    r.paint_script(pkg, CRIMSON)
    for t in lights:
        vals = struct.unpack_from(f'<{t.count}f', pkg.data, t.offset)
        for i in range(2, t.count, 3):
            assert vals[i] >= max(vals[i + 1:i + 3]), t.module


@pytest.mark.parametrize('name', sorted(TRAIT))
def test_trait_effects_recolored(name, tmp_path):
    out = tmp_path / 'x.xxx'
    report = r.paint_package(TRAIT[name], str(out), name, VIOLET)
    orig, res = open(TRAIT[name], 'rb').read(), out.read_bytes()
    mkx_hvs.check(orig, res, name)  # размер и хеш, который игра сверяет при запуске
    pkg, base = Package.load(out), Package.load(TRAIT[name])
    assert blue_samples(base) > 100
    assert blue_samples(pkg, VIOLET) == 0
    for t in r.TRAIT_TEXTURES:
        assert blue_share(pkg, t, VIOLET) < 0.02, t
    systems, tables = TABLES[name]
    assert f'частицы и их свет: {systems} систем, {tables} таблиц' in report[0]
    assert not any('замороженн' in line for line in report)
    # У Вытеснителя и Повелителя бурь таблицы лежат в блоках между окнами хеша: они пересжаты без сдвига.
    checked = any(line.endswith('пересжато без сдвига') for line in report)
    assert checked == (name != 'TRAIT_Raiden1_ScriptAssets')
    base.data[:] = pkg.data
    first = r.first_change(base)
    assert (first < mkx_hvs.editable_from(base)) == checked


SELECT = os.path.join(r.BACKUP, r.SELECT + '.xxx')
SELECT_MODULES = {'ParticleModuleColor', 'ParticleModuleColorOverLife', 'ParticleModuleFXLight'}


@pytest.mark.parametrize('skin', [CRIMSON, VIOLET], ids=lambda s: s.id)
def test_select_screen_lightning_recolored(skin, tmp_path):
    """Экран выбора: свои копии частиц, текстур молний и свечения шляпы — в цвет молний скина, маски не тронуты."""
    out = tmp_path / 'x.xxx'
    report = r.paint_package(SELECT, str(out), r.SELECT, skin)
    assert os.path.getsize(out) == os.path.getsize(SELECT)
    pkg, base = Package.load(out), Package.load(SELECT)
    assert blue_samples(base) > 300
    hues = []
    assert blue_samples(pkg, skin, hues) == 0
    want = hue_of(skin)
    assert hues and all(min(abs(h - want), 360 - abs(h - want)) < 1 for h in hues)
    for t in r.TRAIT_TEXTURES:
        assert blue_share(base, t, skin) > 0.1 and blue_share(pkg, t, skin) < 0.02, t
    assert report[0].startswith('частицы и их свет: 10 систем, 33 таблиц')
    assert not any('замороженн' in line for line in report)
    glow = mm.vector_params(pkg, r.HAT_GLOW[0])[r.HAT_GLOW[1]]
    assert glow[:3] == pytest.approx(r.lightning_rgb(skin))
    base.data[:] = pkg.data
    exports, _ = changed_exports(base)
    assert {n for n, c in exports if c == 'Texture2D'} == set(r.TRAIT_TEXTURES)
    assert {n for n, c in exports if c == 'MaterialInstanceConstant'} == {r.HAT_GLOW[0]}
    assert {c for _, c in exports} - {'Texture2D', 'MaterialInstanceConstant'} == SELECT_MODULES


def test_frozen_tables_are_left_and_reported(monkeypatch):
    pkg = Package.load(TRAIT['TRAIT_Raiden2_ScriptAssets'])
    system = sorted({e.name for e in pkg.exports if e.class_name == 'ParticleSystem'})[0]
    table = mkx_particles.color_tables(pkg, system, lights=True)[0]
    real = mkx_hvs.is_frozen
    monkeypatch.setattr(mkx_hvs, 'is_frozen', lambda p, a, b: a == table.offset or real(p, a, b))
    report = r.paint_trait(pkg, CRIMSON)
    assert f'таблицы с замороженными байтами, остаются как в оригинале: {system}.{table.module}' in report
    n = 4 * table.count
    assert pkg.data[table.offset:table.offset + n] == pkg._orig[table.offset:table.offset + n]


def test_paint_package_refuses_frozen_bytes(tmp_path, monkeypatch):
    def poke_frozen(pkg, skin):
        a, b = mkx_hvs.frozen_ranges(pkg)[0]
        pkg.data[a] ^= 1
        return []
    monkeypatch.setitem(r.PAINTERS, 'TRAIT_Raiden2_ScriptAssets', poke_frozen)
    with pytest.raises(ValueError, match='заморожены'):
        r.paint_package(TRAIT['TRAIT_Raiden2_ScriptAssets'], str(tmp_path / 'x.xxx'), 'TRAIT_Raiden2_ScriptAssets',
                        CRIMSON)
    assert not (tmp_path / 'x.xxx').exists()


def scene_light_colors(pkg):
    out = []
    for e in pkg.exports:
        if e.class_name in r.SCENE_LIGHTS:
            pos = next(p for n, _, p, size in mm._tags(pkg, e.offset) if n == 'LightColor')
            out.append(bytes(pkg.data[pos:pos + 4]))
    return out


def test_scene_lights_only_with_the_flag():
    plain = Package.load(SCRIPT)
    r.paint_script(plain, CRIMSON)
    assert scene_light_colors(plain) == [b'\x2d\x87\xff\x00'] * 15 + [b'\x2d\x87\xe1\x00'] * 5
    lit = Package.load(SCRIPT)
    report = r.paint_script(lit, r.variant(CRIMSON, scene_lights=True))
    assert 'свет сцен рентгена: 20 источников, LightColor -> #ff1408 с прежней яркостью' in report
    assert scene_light_colors(lit) == [bytes((255, 20, 8, 0))] * 15 + [bytes((225, 18, 7, 0))] * 5
    exports, _ = changed_exports(lit)
    extra = exports - changed_exports(plain)[0]
    assert {c for _, c in extra} == set(r.SCENE_LIGHTS) and len(extra) == 2  # у всех экспортов одно имя на класс
    assert sum(e.class_name in r.SCENE_LIGHTS for e in lit.exports) == 20
    with pytest.raises(ValueError, match='LightColor'):  # покраска поверх покраски
        r.patch_scene_lights(lit, VIOLET)


def test_variant_ids_and_titles():
    v = r.variant(CRIMSON, edge=True, scene_lights=True, id_prefix='raiden-lightning-test')
    assert v.id == 'raiden-lightning-test-crimson-edge-lights' and v.edge and v.scene_lights
    assert v.title == 'Багровый монах, с кромкой, со светом сцен (тест, raiden-lightning-test)'
    assert r.variant(VIOLET, id_prefix='raiden-lightning-test').id == 'raiden-lightning-test-violet'
    plain = r.variant(VIOLET)
    assert (plain.id, plain.title, plain.edge, plain.scene_lights) == (VIOLET.id, VIOLET.title, False, False)
    assert r.variant(CRIMSON, edge=True).title == 'Багровый монах, с кромкой (тест)'
    iced = r.variant(CRIMSON, edge=True, id_prefix='raiden-lightning-test', grey_ice=True)
    assert iced.id == 'raiden-lightning-test-crimson-edge-greyice' and iced.grey_ice and not plain.grey_ice
    assert iced.title == 'Багровый монах, с кромкой, с серым льдом (тест, raiden-lightning-test)'
    red = r.variant(CRIMSON, id_prefix='raiden-lightning-test', red_ice=True)
    assert red.id == 'raiden-lightning-test-crimson-edge-redice' and red.edge and red.red_ice
    assert red.title == 'Багровый монах, с кромкой, со льдом в цвет молний (тест, raiden-lightning-test)'


def test_built_item(tmp_path):
    """Собранный пункт: патчи из оригиналов дают result_sha256, превью 768×1024, id тестовый."""
    meta, _ = r.build(CRIMSON, str(tmp_path / CRIMSON.id))
    assert meta['id'] == CRIMSON.id and '-test-' in meta['id'] and meta['id'].startswith('raiden-colors-')
    assert (meta['hero_id'], meta['hero_title'], meta['costume']) == ('Raiden', 'Рейден', 'B')
    assert set(meta['packages']) == {n + '.xxx' for n in r.PAINTERS}
    assert json.load(open(tmp_path / CRIMSON.id / 'skin.json', encoding='utf-8')) == meta
    import hashlib
    for file, info in meta['packages'].items():
        orig = open(os.path.join(r.BACKUP, file), 'rb').read()
        res = skinpatch.apply_patch(orig, open(tmp_path / CRIMSON.id / info['patch'], 'rb').read())
        assert len(res) == info['size'] == len(orig)
        assert hashlib.sha256(res).hexdigest() == info['result_sha256']
        assert hashlib.sha256(orig).hexdigest() == info['original_sha256']
        assert mkx_hvs.file_hash(res) == mkx_hvs.file_hash(orig), file  # иначе игра не запустится
    from PIL import Image
    for name in ('preview.jpg', 'preview_option.jpg'):
        assert Image.open(tmp_path / CRIMSON.id / name).size == (768, 1024)


def test_grey_ice_only_with_the_flag(char_crimson):
    """Лёд телепорта Вытеснителя: без флага на месте, с флагом серый во всём наборе TraitWipe и только там."""
    pkg, report = char_crimson
    ice, grey = (mm.import_ref(pkg, path) for path in r.ICE)
    assert not any('лёд' in line for line in report)
    assert mm.retarget_texture(Package.load(CHAR), ice, grey) == (8, 16)  # 8 материалов и 8 MITV TraitWipe
    iced = Package.load(CHAR)
    report = r.paint_char(iced, r.variant(CRIMSON, edge=True, grey_ice=True))
    assert 'лёд полосы CHAR_Frozen_Diff -> CHAR_Grey: хвостов 8, ReferencedTextures 16' in report
    assert mm.retarget_texture(iced, ice, grey) == (0, 0)
    a, b = np.frombuffer(bytes(pkg.data), np.uint8), np.frombuffer(bytes(iced.data), np.uint8)
    diff = np.flatnonzero(a != b)
    starts = {s for c in diff for s in range(c - 3, c + 1)
              if struct.unpack_from('<i', pkg.data, s)[0] == ice and struct.unpack_from('<i', iced.data, s)[0] == grey}
    assert len(starts) == 24 and all(any(s <= c < s + 4 for s in starts) for c in diff)
    assert not any(mkx_hvs.is_frozen(iced, s, s + 4) for s in starts)
    traitwipe = {e.offset for e in iced.exports if e.class_name.startswith('Material')
                 and any(e.offset <= s < e.offset + e.size for s in starts)}
    assert len(traitwipe) == 16


def ice_shaders(pkg):
    return {b.offset: b for e in pkg.exports if e.class_name == 'ShaderCache' for b in mkx_dxbc.blobs(pkg, e)
            if r._ice_samples(mkx_dxbc.instructions(mkx_dxbc.program(pkg.data, b)[1]))}


def test_red_ice_multiplies_the_ice_by_the_edge_color(char_crimson):
    """Лёд × FX_EdgeColor во всех 28 шейдерах набора; кроме них и их CRC пакет тот же, что с одной кромкой."""
    edged, _ = char_crimson
    red = Package.load(CHAR)
    report = r.paint_char(red, r.variant(CRIMSON, red_ice=True))
    line = next(x for x in report if x.startswith('лёд полосы × FX_EdgeColor'))
    assert 'в коде 28 шейдеров' in line
    shaders = ice_shaders(edged)
    assert len(shaders) == r.ICE_SHADER_COUNT == 28
    a, b = np.frombuffer(bytes(edged.data), np.uint8), np.frombuffer(bytes(red.data), np.uint8)
    for c in np.flatnonzero(a != b):
        assert any(s.offset <= c < s.offset + s.size + 4 for s in shaders.values()), c
    for off, blob in shaders.items():
        data = bytes(red.data[off:off + blob.size])
        assert mkx_dxbc.checksum(data) == data[4:20]
        assert mkx_dxbc.code_crc(data) == struct.unpack_from('<I', red.data, off + blob.size)[0]
        assert not mkx_hvs.is_frozen(red, off, off + blob.size + 4)
        before = mkx_dxbc.instructions(mkx_dxbc.program(edged.data, blob)[1])
        after = mkx_dxbc.instructions(mkx_dxbc.program(red.data, blob)[1])
        ops = [w[0] & 0x7ff for w in after]
        k = next(i for i, w in enumerate(after) if w[0] & 0x7ff == r.OP_MUL
                 and any(op.type == 8 for op in mkx_dxbc.operands(w)) and w not in before)
        nops = 0
        while ops[k + 1 + nops] == mkx_dxbc.OPCODE_NOP:
            nops += 1
        assert [w[0] & 0x7ff for w in before] == ops[:k] + ops[k + 1 + nops:]  # вставка и nop, остальное то же
        new = mkx_dxbc.operands(after[k])
        assert new[1].index == new[0].index and new[2].type == 8 and new[2].index[0] == 0  # rA = rA × cb0[кромка]
        assert f'@{off:#x} cb0[{new[2].index[1]}]' in line


def test_red_ice_takes_every_pixel_shader_of_the_trait_wipe_set():
    """28 шейдеров берутся по карте шейдеров восьми материалов TraitWipe: это все шейдеры набора и все шейдеры
    пакета с выборкой льда. Поиск только по образцу кода 10.12 нашёл 8 из 28."""
    pkg = Package.load(CHAR)
    shaders = r.trait_wipe_pixel_shaders(pkg)
    assert set(shaders) == set(ice_shaders(pkg)) and len(shaders) == 28
    assert {c for c, _ in shaders.values()} == {'SeekFreeShaderCache_6', 'SeekFreeShaderCache_7'}
    done, frozen = r.redden_ice(pkg)
    assert {offset for _, offset, _ in done} == set(shaders) and not frozen


def test_frozen_ice_is_refused_in_b(monkeypatch):
    pkg = Package.load(CHAR)
    first = min(r.trait_wipe_pixel_shaders(pkg))
    real = mkx_hvs.is_frozen
    monkeypatch.setattr(mkx_hvs, 'is_frozen', lambda p, a, b: a == first or real(p, a, b))
    with pytest.raises(ValueError, match='замороженные'):
        r.paint_char(pkg, r.variant(CRIMSON, red_ice=True))


def test_red_ice_needs_the_edge_and_excludes_grey_ice():
    with pytest.raises(ValueError, match='FX_EdgeColor'):
        r.paint_char(Package.load(CHAR), dataclasses.replace(CRIMSON, red_ice=True))
    with pytest.raises(ValueError, match='либо серый, либо красный'):
        r.paint_char(Package.load(CHAR), dataclasses.replace(CRIMSON, edge=True, red_ice=True, grey_ice=True))


def test_no_edge_by_default_leaves_materials_alone():
    pkg = Package.load(CHAR)
    report = r.paint_char(pkg, CRIMSON)
    assert 'FX_EdgeColor не тронут: кромка вспышек останется голубой' in report
    exports, _ = changed_exports(pkg)
    assert {c for _, c in exports} == {'MaterialInstanceConstant'}


def test_copies_only_when_the_skin_touches_the_effects():
    assert r.painters(CRIMSON) == r.PAINTERS
    for skin in (r.variant(CRIMSON, edge=True), r.variant(CRIMSON, grey_ice=True), r.variant(CRIMSON, red_ice=True)):
        assert set(r.painters(skin)) == set(r.PAINTERS) | set(r.COPIES)
        assert all(r.painters(skin)[n] is r.paint_copy for n in r.COPIES)


@pytest.fixture(scope='module')
def red_b():
    pkg = Package.load(CHAR)
    r.paint_char(pkg, r.variant(CRIMSON, red_ice=True))
    return pkg


# Хвостов с FX_EdgeColor (у A в наборах есть материалы, которых нет у B) и шейдеров льда с замороженными байтами.
COPY_FACTS = {'CHAR_Raiden_A': (45, 0), 'CHAR_Raiden_C': (38, 0), 'CHAR_Raiden_I': (38, 2)}


@pytest.mark.parametrize('name', r.COPIES)
def test_copy_gets_the_same_edge_and_ice_as_b(name, red_b):
    """Копия наборов вспышек: та же кромка и тот же код льда, что у B, байт в байт; замороженный лёд — в отчёте."""
    skin = r.variant(CRIMSON, red_ice=True)
    pkg = Package.load(COPY[name])
    report = r.paint_copy(pkg, skin)
    tails, frozen = COPY_FACTS[name]
    assert f'FX_EdgeColor {r.edge_color(CRIMSON)}: хвостов {tails}, выражений {tails}' in report
    shaders = r.trait_wipe_pixel_shaders(pkg)
    assert len(shaders) == 28
    line = next(x for x in report if x.startswith('лёд полосы × FX_EdgeColor'))
    assert f'в коде {28 - frozen} шейдеров' in line
    b_by_code = {bytes(red_b._orig[b.offset:b.offset + b.size]): bytes(red_b.data[b.offset:b.offset + b.size])
                 for _, b in r.trait_wipe_pixel_shaders(red_b).values()}
    left = []
    for off, (cache, blob) in shaders.items():
        before, after = (bytes(x[off:off + blob.size]) for x in (pkg._orig, pkg.data))
        if mkx_hvs.is_frozen(pkg, off, off + blob.size + 4):
            assert after == before
            left.append((off, f'{cache}@{off:#x}'))
        else:
            assert after == b_by_code[before]  # тот же байткод — та же правка
    assert len(left) == frozen
    if frozen:
        assert report[-1] == 'шейдеры льда с замороженными байтами, лёд в них голубой: ' + ', '.join(
            x for _, x in sorted(left))
    exports, _ = changed_exports(pkg)
    assert {c for _, c in exports} == {'Material', 'MaterialExpressionVectorParameter', 'ShaderCache'}


def test_copy_package_keeps_the_start_up_hash(tmp_path):
    name = 'CHAR_Raiden_I'
    out = tmp_path / 'x.xxx'
    r.paint_package(COPY[name], str(out), name, r.variant(CRIMSON, red_ice=True))
    mkx_hvs.check(open(COPY[name], 'rb').read(), out.read_bytes(), name)
