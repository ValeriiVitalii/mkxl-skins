import json
import os

import pytest

import paint_raiden_tournament as r
import set1_skins as s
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
    (previews / item.id / 'preview.jpg').write_bytes(b'jpeg')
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
    assert sorted(os.listdir(out)) == ['CHAR_Raiden_B.patch', 'preview.jpg', 'skin.json']
    assert not os.path.exists(str(out) + '.tmp')


def test_colour_row_paints_over_the_gear_package(tmp_path):
    """Поверх пакета B (здесь оригинала вместо экипировки) — расцветка, кромка и лёд во всех костюмах."""
    item = s.items()[1]
    meta, report = s.build_item(item, ORIG_B, str(tmp_path))
    assert set(meta['packages']) == {n + '.xxx' for n in r.painters(item.skin)}
    assert r.SELECT + '.xxx' in meta['packages']  # молнии на экране выбора — свой пакет
    assert (meta['set'], meta['palette'], meta['costume']) == ('set1', 'raiden-crimson', 'B')
    assert any(line.startswith('FX_EdgeColor (1.7, 0.102, 0.102') for line in report['CHAR_Raiden_A'])
    assert not os.path.exists(tmp_path / 'paint')
    assert not any(n.endswith('.jpg') for n in os.listdir(tmp_path / 'menu' / item.id))  # концепт — не превью


def test_build_removes_rows_that_are_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'items', lambda: [s.Item('raiden-set1', 'default', 'По умолчанию')])
    stale = tmp_path / 'menu' / 'raiden-old-set1'
    stale.mkdir(parents=True)
    (stale / 'skin.json').write_text('{}')
    s.build(str(tmp_path), gear=ORIG_B)
    assert os.listdir(tmp_path / 'menu') == ['raiden-set1']


@pytest.mark.parametrize('key', s.PALETTES)
def test_palette_titles_come_from_the_colour_schemes(key):
    assert '(тест)' in r.SKINS[key].title  # иначе replace в items ничего не уберёт и название не изменится
