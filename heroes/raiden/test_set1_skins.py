import dataclasses
import json
import os

import numpy as np
import pytest

import paint_raiden_tournament as r
import set1_skins as s     # добавляет папку экипировки в путь импорта
import gear_bracers
import gear_lib
import gear_pads
import gear_shins
import mkx_material as mm
import mkx_package
import skinpatch

ORIG_B = os.path.join(r.BACKUP, 'CHAR_Raiden_B.xxx')


def test_set_rows_are_the_costume_colours_and_each_palette():
    items = s.items()
    assert [i.id for i in items] == ['raiden-set1', 'raiden-crimson-set1', 'raiden-violet-set1']
    assert [i.palette for i in items] == ['default', 'raiden-crimson', 'raiden-violet']
    assert [i.title for i in items] == [f'Набор 1 «Страж грозы» — {t}'
                                        for t in ('По умолчанию', 'Багровый монах', 'Лиловая буря')]
    assert items[0].skin is None
    for item in items[1:]:
        # Кромка и лёд во всех костюмах — в игре проверено 10.12 на «Багровом монахе».
        assert item.skin.edge and item.skin.red_ice and not item.skin.grey_ice and not item.skin.scene_lights
        assert set(r.painters(item.skin)) == set(r.PAINTERS) | set(r.COPIES)
        assert item.skin.lightning == r.SKINS[item.palette.split('-')[1]].lightning


def test_pack_writes_a_set_row_with_game_shots_only(tmp_path):
    item = s.items()[0]
    previews = tmp_path / 'previews'
    (previews / item.id).mkdir(parents=True)
    (previews / item.id / 'preview_both.jpg').write_bytes(b'jpeg')
    (previews / item.id / 'source_both.webp').write_bytes(b'webp')
    out = tmp_path / 'menu' / item.id
    meta = s.pack(str(out), item, {s.CHAR: ORIG_B}, previews=str(previews))
    assert meta == json.loads((out / 'skin.json').read_text(encoding='utf-8'))
    keys = ('id', 'hero_id', 'costume', 'costume_title', 'set', 'set_title', 'palette', 'palette_title')
    assert {k: meta[k] for k in keys} == {
        'id': 'raiden-set1', 'hero_id': 'Raiden', 'costume': 'B', 'costume_title': 'Турнирный', 'set': 'set1',
        'set_title': 'Набор 1 «Страж грозы»', 'palette': 'default', 'palette_title': 'По умолчанию'}
    e = meta['packages']['CHAR_Raiden_B.xxx']
    orig = open(ORIG_B, 'rb').read()
    assert skinpatch.apply_patch(orig, (out / e['patch']).read_bytes()) == orig
    assert sorted(os.listdir(out)) == ['CHAR_Raiden_B.patch', 'preview_both.jpg', 'skin.json']
    assert not os.path.exists(str(out) + '.tmp')


def test_colour_row_paints_over_the_gear_package(tmp_path):
    """Поверх пакета B (здесь оригинала вместо экипировки) — расцветка, кромка и лёд во всех костюмах."""
    item = s.items()[1]
    meta, report = s.build_item(item, {s.CHAR: ORIG_B}, str(tmp_path))
    assert set(meta['packages']) == {n + '.xxx' for n in r.painters(item.skin)}
    assert r.SELECT + '.xxx' in meta['packages']  # молнии на экране выбора — свой пакет
    assert (meta['set'], meta['palette'], meta['costume']) == ('set1', 'raiden-crimson', 'B')
    assert any(line.startswith('FX_EdgeColor (1.7, 0.102, 0.102') for line in report['CHAR_Raiden_A'])
    assert not os.path.exists(tmp_path / 'paint')
    shots = [n for n in os.listdir(tmp_path / 'menu' / item.id) if n.endswith('.jpg')]
    assert shots == ['preview_both.jpg']    # снимок из skins/previews, а не концепт расцветки


def test_rows_take_every_gear_package_as_base(tmp_path, monkeypatch):
    """Экипировка меняет и пакет скриптов, и экран выбора (талисманы Повелителя бурь): расцветка красит их поверх
    экипировки, а пункт на родных цветах несёт все три пакета."""
    gear = {s.CHAR: 'gear/CHAR_Raiden_B.xxx', s.SCRIPT: 'gear/Char_Raiden_B_ScriptAssets.xxx',
            r.SELECT: 'gear/UI_PS_RAIDEN_SCRIPTASSETS.xxx'}
    painted, packed = {}, {}

    def paint(src, dst, name, skin):
        painted[name] = src
        return []

    monkeypatch.setattr(s.r, 'paint_package', paint)
    monkeypatch.setattr(s, 'pack', lambda out, item, built: packed.setdefault(item.id, built))
    monkeypatch.setattr(s, 'red_option_pads', lambda src, dst: painted.update(default=src) or [])
    default, colour = s.items()[:2]
    s.build_item(default, gear, str(tmp_path))
    assert painted.pop('default') == gear[s.CHAR]
    assert set(packed[default.id]) == set(gear)
    assert {n: p for n, p in packed[default.id].items() if n != s.CHAR} == {n: p for n, p in gear.items() if n != s.CHAR}
    s.build_item(colour, gear, str(tmp_path))
    assert {n: painted[n] for n in gear} == gear
    assert all(src == os.path.join(r.BACKUP, n + '.xxx') for n, src in painted.items() if n not in gear)


@pytest.fixture(scope='module')
def gear_package(tmp_path_factory):
    """Оригинал с наплечниками, наручами и поножами."""
    root = tmp_path_factory.mktemp('gear')
    path = gear_lib.ORIG
    for i, build in enumerate((gear_pads.build, gear_bracers.build, gear_shins.build)):
        path = build(str(root / str(i) / 'CHAR_Raiden_B.xxx'), path)
    return path


@pytest.fixture(scope='module')
def default_option(tmp_path_factory, gear_package):
    out = str(tmp_path_factory.mktemp('default') / 'CHAR_Raiden_B.xxx')
    s.red_option_pads(gear_package, out)
    return mkx_package.Package.load(out)


def test_option_pads_of_the_costume_colours_are_red_like_the_bracers(gear_package, default_option):
    old, new = mkx_package.Package.load(gear_package), default_option
    pads, bracers = ({**mm.vector_params(new, m), **mm.scalar_params(new, m)}
                     for m in ('RA_B1_Cloth1_AP_MIC', 'RA_B1_Cloth2_AP_MIC'))
    assert pads['PRIMARY_AlbedoTint'] == bracers['PRIMARY_AlbedoTint'] == pytest.approx((1.5, 0.1, 0.1, 1.0))
    assert pads['PRIMARY_AlbedoTintDesaturate'] == bracers['PRIMARY_AlbedoTintDesaturate'] == 1.0
    assert pads['ALTERNATE_AlbedoTint'] == mm.vector_params(old, 'RA_B1_Cloth1_AP_MIC')['ALTERNATE_AlbedoTint']
    changed = [a.name for a, b in zip(old.exports, new.exports)
               if old.data[a.offset:a.offset + a.size] != new.data[b.offset:b.offset + b.size]]
    assert sorted(changed) == ['RA_B1_Cloth1_AP_MIC', 'Raiden_B_Pmsk']
    # Pmsk.B у первого игрока ничего не красит, пока у его материалов нет оттенков.
    for mic in ('RA_B1_Cloth1_MIC', 'RA_B1_Cloth2_MIC'):
        assert not [k for k in r._slots(new, mic, 'VectorParameterValues') if k.endswith('AlbedoTint')]


def test_option_keeps_the_straw_trim_of_pads_bracers_and_shins(gear_package, default_option):
    tex = gear_lib.read_textures(default_option, [s.DIFF, s.PMSK])
    diff, pmsk = (np.asarray(tex[n].convert('RGBA')) for n in (s.DIFF, s.PMSK))
    before = np.asarray(gear_lib.read_textures(mkx_package.Package.load(gear_package), [s.PMSK])[s.PMSK].convert('RGBA'))
    body = gear_lib.Edit.load(default_option, gear_lib.BODY)
    warm = diff[..., 0].astype(int) - diff[..., 2] > 40
    navy = diff[..., 2].astype(int) - diff[..., 0] > 15
    for section, mic in ((0, 'RA_B1_Cloth1_AP_MIC'), (1, 'RA_B1_Cloth2_AP_MIC')):
        tints, scalars = mm.vector_params(default_option, mic), mm.scalar_params(default_option, mic)
        mask = gear_lib.texel_mask(body.UV[:, :2], body.tris[gear_lib.section_rows(body, section)], 2048)
        mask &= before[..., 2] < 100        # слой PRIMARY: вещи набора, без самого кимоно
        for part, want in ((mask & warm, 'солома'), (mask & navy, 'красный')):
            raw = diff[part][:, :3]
            look = r._to_srgb(r.costume_layers(
                r._from_srgb(raw), pmsk[part][:, 2] / 255, tints['PRIMARY_AlbedoTint'], tints.get('ALTERNATE_AlbedoTint', (1,) * 4),
                (scalars['PRIMARY_AlbedoTintDesaturate'], 0.0)))
            if want == 'солома':        # как у первого игрока
                assert np.percentile(np.abs(look - raw).max(1), 95) <= 4
            else:
                assert np.median(look[:, 0]) > 35 and np.median(look[:, 1:]) < 12


def test_option_trim_touches_no_other_part_of_the_atlas(gear_package, default_option):
    old, new = (np.asarray(gear_lib.read_textures(p, [s.PMSK])[s.PMSK].convert('RGBA'))
                for p in (mkx_package.Package.load(gear_package), default_option))
    assert np.abs(new[..., [0, 1, 3]].astype(int) - old[..., [0, 1, 3]]).max() <= 4     # только B, остальное — BC7
    straw = s.straw_texels(mkx_package.Package.load(gear_package))
    blocks = lambda m: m.reshape(512, 4, 512, 4).any((1, 3))  # noqa: E731
    assert not (blocks((new != old).any(-1)) & ~blocks(straw)).any()


def test_option_trim_needs_the_gear_in_the_package(tmp_path):
    with pytest.raises(ValueError, match='экипировка не собрана'):
        s.red_option_pads(ORIG_B, str(tmp_path / 'CHAR_Raiden_B.xxx'))


def test_option_without_pads_keeps_the_kimono_tint(tmp_path):
    shins, out = str(tmp_path / 'shins.xxx'), str(tmp_path / 'CHAR_Raiden_B.xxx')
    gear_shins.build(shins, gear_lib.ORIG)
    s.red_option_pads(shins, out, ('shins',))
    old, new = mkx_package.Package.load(shins), mkx_package.Package.load(out)
    changed = [a.name for a, b in zip(old.exports, new.exports)
               if old.data[a.offset:a.offset + a.size] != new.data[b.offset:b.offset + b.size]]
    assert changed == ['Raiden_B_Pmsk']


def test_gear_packages_are_the_three_packages_of_the_gear_item(monkeypatch):
    calls = []
    for fn in ('build_steps', 'script_package', 'ui_package'):
        monkeypatch.setattr(s.gear_tests, fn, lambda key, root, fn=fn: calls.append((fn, key, root)) or fn)
    assert s.gear_packages('g') == {s.CHAR: 'build_steps', s.SCRIPT: 'script_package', r.SELECT: 'ui_package'}
    assert {(key, root) for _, key, root in calls} == {('all', 'g')}


def test_trial_rows_are_their_palette_with_the_change(monkeypatch):
    monkeypatch.setattr(s, 'TRIALS', {'collar': ('violet', 'ворот + чёрный', {'pads_paint': ('#463c68', '#1e1c22')}),
                                      'plain': ('crimson', 'без кромки', {'edge': False})})
    rows = {i.palette: i for i in s.items()}
    trials = s.trial_items()
    assert [i.id for i in trials] == ['raiden-violet-set1-test-collar', 'raiden-crimson-set1-test-plain']
    for item, (palette, label, change) in zip(trials, s.TRIALS.values()):
        base = rows[f'raiden-{palette}']
        assert '-test-' in item.id and item.palette != base.palette
        assert item.title == f'Набор 1 «Страж грозы» — {base.palette_title}: {label} (тест)'
        assert dataclasses.replace(item.skin, id=base.skin.id, title=base.skin.title, **{
            k: getattr(base.skin, k) for k in change}) == base.skin
        assert all(getattr(item.skin, k) == v for k, v in change.items())


def test_build_removes_rows_that_are_gone(tmp_path, monkeypatch, gear_package):
    monkeypatch.setattr(s, 'items', lambda: [s.Item('raiden-set1', 'default', 'По умолчанию')])
    monkeypatch.setattr(s, 'trial_items', lambda: [])
    stale = tmp_path / 'menu' / 'raiden-old-set1'
    stale.mkdir(parents=True)
    (stale / 'skin.json').write_text('{}')
    s.build(str(tmp_path), gear={s.CHAR: gear_package})
    assert os.listdir(tmp_path / 'menu') == ['raiden-set1']


@pytest.mark.parametrize('key', s.PALETTES)
def test_palette_titles_come_from_the_colour_schemes(key):
    assert '(тест)' in r.SKINS[key].title  # иначе replace в items ничего не уберёт и название не изменится
