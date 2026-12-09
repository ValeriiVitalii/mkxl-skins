import colorsys
import dataclasses
import json
import os
import struct

import numpy as np
import pytest

import mkx_hvs
import mkx_material as mm
import mkx_particles
import mkx_texture
import paint_raiden_tournament as r
import skinpatch
from mkx_package import Package

CHAR = os.path.join(r.BACKUP, 'CHAR_Raiden_B.xxx')
SCRIPT = os.path.join(r.BACKUP, 'Char_Raiden_B_ScriptAssets.xxx')
TRAIT = {n: os.path.join(r.BACKUP, n + '.xxx') for n in r.PAINTERS if n.startswith('TRAIT_')}
CRIMSON, VIOLET = r.SKINS['crimson'], r.SKINS['violet']
SYSTEMS = {'TRAIT_Raiden2_ScriptAssets': 11, 'TRAIT_Raiden3_ScriptAssets': 17}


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
    cases = [('RA_B1_Cloth1_MIC', skin.main['kimono'], 'kimono', False),
             ('RA_B1_Cloth1_AP_MIC', skin.option['kimono'], 'kimono', False),
             ('RA_B1_Cloth2_MIC', skin.main['wraps'], 'wraps', True),
             ('RA_B1_Cloth2_AP_MIC', skin.option['wraps'], 'wraps', True),
             ('RA_B1_Cloth3_MIC', skin.band, 'band', True),
             ('RA_B1_Leather_MIC', skin.hood, 'hood', True)]
    for mic, target, zone, desat in cases:
        want = r.lin(target) ** (1 / 2.2) * 255
        got = np.array(plan[mic]['PRIMARY_AlbedoTint'][:3]) / np.array(skin.gain.get(mic, (1, 1, 1)))
        assert np.allclose(screen(got, r.LIT[zone], desat), want, atol=1.5), mic
        if 'ALTERNATE_AlbedoTint' in plan[mic]:
            assert plan[mic]['ALTERNATE_AlbedoTint'] == plan[mic]['PRIMARY_AlbedoTint']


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
    # Убраны только скаляры, равные умолчанию базового материала; остальные на месте.
    for mic in r.costume_plan(CRIMSON):
        before, after = mm.scalar_params(orig, mic), mm.scalar_params(pkg, mic)
        for k, v in before.items():
            if k in after:
                assert after[k] == v or 'Desaturate' in k
            else:
                assert r.COSTUME_DEFAULTS[k] == pytest.approx(v)
        assert mm.get_object_refs(pkg, mic, 'Parent') == mm.get_object_refs(orig, mic, 'Parent')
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
    """Синие отсчёты в таблицах частиц и их света за проверяемой игрой частью; on_target собирает перекрашенные."""
    found = 0
    for s in sorted({e.name for e in pkg.exports if e.class_name == 'ParticleSystem'}):
        for t in mkx_particles.color_tables(pkg, s, lights=True, start=mkx_hvs.editable_from(pkg)):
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
def test_trait_effects_recolored(name):
    pkg = Package.load(TRAIT[name])
    report = r.paint_trait(pkg, VIOLET)
    assert blue_samples(pkg, VIOLET) == 0
    for t in r.TRAIT_TEXTURES:
        assert blue_share(pkg, t, VIOLET) < 0.02, t
    assert r.first_change(pkg) >= mkx_hvs.editable_from(pkg)
    # У Вытеснителя и Повелителя бурь все таблицы цвета частиц лежат в чанках, которые игра сверяет при запуске.
    kept = any(line.startswith('в проверяемой игрой части') for line in report)
    assert kept == (name != 'TRAIT_Raiden1_ScriptAssets')
    if kept:
        assert f'частицы и их свет: {SYSTEMS[name]} систем, 0 цветов' in report


def test_paint_package_refuses_edits_in_the_checked_part(tmp_path, monkeypatch):
    def poke_checked(pkg, skin):
        pkg.data[mkx_hvs.editable_from(pkg) - 64] ^= 1
        return []
    monkeypatch.setitem(r.PAINTERS, 'TRAIT_Raiden2_ScriptAssets', poke_checked)
    with pytest.raises(ValueError, match='игра сверяет пакет'):
        r.paint_package(TRAIT['TRAIT_Raiden2_ScriptAssets'], str(tmp_path / 'x.xxx'), 'TRAIT_Raiden2_ScriptAssets',
                        CRIMSON)


def test_built_item(tmp_path):
    """Собранный пункт: патчи из оригиналов дают result_sha256, превью 768×1024, id тестовый."""
    meta, _ = r.build(CRIMSON, str(tmp_path / CRIMSON.id))
    assert meta['id'] == CRIMSON.id and '-test-' in meta['id'] and meta['id'].startswith('raiden-colors-')
    assert (meta['hero_id'], meta['hero_title']) == ('Raiden', 'Рейден')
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


def test_no_edge_by_default_leaves_materials_alone():
    pkg = Package.load(CHAR)
    report = r.paint_char(pkg, CRIMSON)
    assert 'FX_EdgeColor не тронут: кромка вспышек останется голубой' in report
    exports, _ = changed_exports(pkg)
    assert {c for _, c in exports} == {'MaterialInstanceConstant'}
