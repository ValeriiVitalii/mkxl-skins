import hashlib
import json
import os

import numpy as np
import pytest
from PIL import Image

import build_druza
import druza_skins
import skinpatch
from druza_paint import CRYSTAL_RGB
from druza_testlib import BACKUP

FINISHED = ['tremor-blood-crystal', 'tremor-shinnok-amethyst']      # тёмный «Кровавый кристалл» пользователь убрал


def sha(b):
    return hashlib.sha256(b).hexdigest()


def blood():
    return next(m for m in druza_skins.finished_skins() if m['id'] == 'tremor-blood-crystal')


def test_finished_skins_in_dist():
    assert [m['id'] for m in druza_skins.finished_skins()] == FINISHED


def test_finished_skins_skip_tests_own_and_retired(tmp_path):
    # тестовые скины другой сессии меняются на ходу, свои пункты набора не должны собираться поверх себя,
    # убранные пользователем расцветки не собираются, даже если их папка ещё лежит
    for sid in ('tremor-a', 'tremor-shinnok-test-bone', 'tremor-a-druza', 'tremor-druza', 'tremor-a-set1',
                'tremor-set1', 'tremor-blood-crystal-dark', 'scorpion-a'):
        (tmp_path / sid).mkdir()
        hero = 'Scorpion' if sid.startswith('scorpion') else 'Tremor'
        (tmp_path / sid / 'skin.json').write_text(json.dumps({'format': 1, 'id': sid, 'hero_id': hero, 'packages': {}}))
    assert [m['id'] for m in druza_skins.finished_skins(str(tmp_path))] == ['tremor-a']


def test_skin_file_matches_result_hash():
    meta = blood()
    for file, e in meta['packages'].items():
        assert sha(druza_skins.skin_file(druza_skins.DIST, meta, file)) == e['result_sha256']


def test_skin_file_rejects_wrong_result():
    meta = blood()
    meta['packages']['CHAR_Tremor_A.xxx'] = dict(meta['packages']['CHAR_Tremor_A.xxx'], result_sha256='0' * 64)
    with pytest.raises(ValueError):
        druza_skins.skin_file(druza_skins.DIST, meta, 'CHAR_Tremor_A.xxx')


def test_crystal_rgb_follows_main_tint():
    r, g, b = druza_skins.crystal_rgb((0.6, 0.03, 0.0))          # «Кровавый кристалл»
    assert r > g + 100 and r > b + 100
    r, g, b = druza_skins.crystal_rgb((0.4, 0.04, 0.9))          # аметист
    assert b > r > g + 40
    for tint in ((0.6, 0.03, 0.0), (0.4, 0.04, 0.9)):            # яркость как у кристаллов «Друзы»
        assert abs(max(druza_skins.crystal_rgb(tint)) - max(CRYSTAL_RGB)) <= 1


def test_variants():
    v = druza_skins.variants()
    assert [x.id for x in v] == ['tremor-set1'] + [s + '-set1' for s in FINISHED]
    assert [x.title for x in v] == ['Набор 1 — По умолчанию', 'Набор 1 — Кровавый кристалл',
                                    'Набор 1 — Порча Шиннока, аметист']
    assert v[0].base is None and np.allclose(v[0].crystal, CRYSTAL_RGB)
    assert [x.base['id'] for x in v[1:]] == FINISHED
    r, g, b = v[1].crystal
    assert r > g + 100


@pytest.fixture(scope='module')
def char():
    return build_druza.OUT if os.path.exists(build_druza.OUT) else build_druza.main()


def test_pack_plain(tmp_path, char):
    meta = druza_skins.pack(str(tmp_path), 'tremor-set1', 'Набор 1 — По умолчанию', char, previews_dir=str(tmp_path / 'none'))
    assert meta == json.loads((tmp_path / 'skin.json').read_text(encoding='utf-8'))
    assert (meta['format'], meta['id'], meta['title'], meta['hero_id'], meta['hero_title']) == \
           (1, 'tremor-set1', 'Набор 1 — По умолчанию', 'Tremor', 'Тремор')
    # набор и расцветка — для будущего переключателя «набор × расцветка»; формат 1 лишние поля пропускает
    assert (meta['set'], meta['set_title'], meta['palette'], meta['palette_title']) == \
           ('set1', 'Набор 1', 'default', 'По умолчанию')
    assert list(meta['packages']) == ['CHAR_Tremor_A.xxx']
    e = meta['packages']['CHAR_Tremor_A.xxx']
    orig, res = open(BACKUP, 'rb').read(), open(char, 'rb').read()
    assert (e['size'], e['original_sha256'], e['result_sha256']) == (len(orig), sha(orig), sha(res))
    assert skinpatch.apply_patch(orig, (tmp_path / e['patch']).read_bytes()) == res
    # превью — только кадры из игры; пока их нет, окно переключателя показывает заглушку, рендер не подставляется
    assert not (tmp_path / 'preview.jpg').exists() and not (tmp_path / 'preview_option.jpg').exists()


def test_pack_on_skin_keeps_its_other_packages(tmp_path, char):
    src = blood()
    meta = druza_skins.pack(str(tmp_path), 'x-set1', 'X', char, base=src)
    assert (meta['set'], meta['palette'], meta['palette_title']) == ('set1', src['id'], src['title'])
    assert set(meta['packages']) == set(src['packages'])
    assert meta['packages']['CHAR_Tremor_A.xxx']['result_sha256'] == sha(open(char, 'rb').read())
    for f, e in src['packages'].items():
        if f != 'CHAR_Tremor_A.xxx':
            assert meta['packages'][f] == e
            assert (tmp_path / e['patch']).read_bytes() == open(os.path.join(druza_skins.DIST, src['id'], e['patch']), 'rb').read()


def test_pack_takes_game_frames_when_present(tmp_path, char):
    # кадры из игры кладёт основная сессия в skins/previews/<id>/; пересборка не должна их затирать рендером
    frames = tmp_path / 'previews' / 'x-set1'
    frames.mkdir(parents=True)
    Image.new('RGB', (768, 1024), (200, 0, 0)).save(frames / 'preview.jpg')
    Image.new('RGB', (768, 1024), (0, 0, 200)).save(frames / 'preview_option.jpg')
    out = tmp_path / 'out'
    druza_skins.pack(str(out), 'x-set1', 'X', char, previews_dir=str(tmp_path / 'previews'))
    for name in ('preview.jpg', 'preview_option.jpg'):
        assert (out / name).read_bytes() == (frames / name).read_bytes()


def test_pack_refuses_changed_import_table(tmp_path, char):
    # игра не запускается, пока в Asset/ лежит пакет с изменённой таблицей импортов (6.12.2026, свечение вариантом 1)
    import struct
    from mkx_package import IMPORT_OFFSET_OFF, Package
    p = Package.load(char)
    at = struct.unpack_from('<Q', p.data, IMPORT_OFFSET_OFF)[0] + 100 * 44 + 28
    p.data[at] ^= 0xFF
    broken = tmp_path / 'CHAR_Tremor_A.xxx'
    p.save(str(broken), target_size=os.path.getsize(BACKUP))
    with pytest.raises(ValueError, match='таблиц'):
        druza_skins.pack(str(tmp_path / 'out'), 'x-set1', 'X', str(broken))
    assert not (tmp_path / 'out' / 'skin.json').exists()


@pytest.fixture(scope='module')
def variant_root(tmp_path_factory):
    v = druza_skins.variants()[0]
    root = tmp_path_factory.mktemp('variant')
    return root / v.id, druza_skins.build_variant(v, str(root))


def _edit(path):
    from mkx_package import Package
    from slots import MeshEdit
    return MeshEdit.load(Package.load(str(path)))


def test_build_variant_keeps_druza_and_belt_stages(variant_root):
    # «Друза» и «Друза + пояс» остаются рядом: от них собираются и проверяются следующие вещи набора
    import set1_belt
    root, path = variant_root
    assert path == str(root / 'CHAR_Tremor_A.xxx')
    want = _edit(root / 'druza' / 'CHAR_Tremor_A.xxx')
    before = want.P.copy()
    set1_belt.apply(want)
    got = _edit(root / 'belt' / 'CHAR_Tremor_A.xxx')
    assert np.allclose(got.P, want.P, atol=1e-4)
    assert (np.abs(got.P - before).max(1) > 0.5).sum() > 50


def test_build_variant_stacks_every_thing_of_the_set(variant_root):
    from mkx_package import Package
    root, path = variant_root
    # предплечья последними: они красят каменный прямоугольник, из которого остальные вещи берут камень
    # свечения нет: вариант 1 правит таблицу импортов, и игра с таким пакетом не запускается
    assert druza_skins.LAYERS == ('mask', 'back', 'arms')
    belt, full = _edit(root / 'belt' / 'CHAR_Tremor_A.xxx'), _edit(path)
    assert os.path.getsize(path) == os.path.getsize(BACKUP)
    # маска 548 вершин, предплечья 890, щитки на спине 168
    assert (np.abs(full.P - belt.P).max(1) > 0.01).sum() > 1400

    def degenerate(e):
        t = e.tris.astype('i8')
        return int(((t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])).sum())

    assert degenerate(belt) - degenerate(full) == 72            # четыре щитка по 18 треугольников

    def mic(pkg):
        e = next(e for e in pkg.exports if e.name == 'TR_A1_Metal_MIC')
        return bytes(pkg.data[e.offset:e.offset + e.size])

    # материал металла прежний: свечение его меняло, а свечения в наборе больше нет
    assert mic(Package.load(str(root / 'belt' / 'CHAR_Tremor_A.xxx'))) == mic(Package.load(path))
    assert not (root / 'steps').exists()
