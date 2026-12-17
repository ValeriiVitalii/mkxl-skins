import json
import os
import random

import pytest

import mkx_hvs
from mkx_package import CHUNK_ENTRY, CHUNK_TABLE_OFF, Package

BACKUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backup')
# Третье поле строк X64TOCClear.txt для оригиналов.
TOC = {'CHAR_Raiden_B.xxx': 3949476401, 'Char_Raiden_B_ScriptAssets.xxx': 4001229170,
       'TRAIT_Raiden1_ScriptAssets.xxx': 841090930, 'TRAIT_Raiden2_ScriptAssets.xxx': 1867135227,
       'TRAIT_Raiden3_ScriptAssets.xxx': 2859889790, 'CHAR_Tremor_A.xxx': 1401743104,
       'Char_Tremor_A_ScriptAssets.xxx': 2761783983, 'TRAIT_TREMOR3_SCRIPTASSETS.xxx': 3045458702}


def read(name):
    return open(os.path.join(BACKUP, name), 'rb').read()


@pytest.mark.parametrize('name', sorted(TOC))
def test_file_hash_matches_the_toc(name):
    assert mkx_hvs.file_hash(read(name)) == TOC[name]


def test_only_checked_bytes_matter():
    data = bytearray(read('TRAIT_Raiden3_ScriptAssets.xxx'))
    ranges = mkx_hvs.checked_ranges(data)
    assert len(ranges) == 9 and mkx_hvs.last_checked(data) == 0x10f7fc
    for pos in (0x100, 0x1FFF, 0x6000, mkx_hvs.last_checked(data), len(data) - 1):  # заголовок, хвост куска, дальше
        assert not any(a <= pos < b for a, b in ranges)
        data[pos] ^= 0xFF
        assert mkx_hvs.file_hash(data) == TOC['TRAIT_Raiden3_ScriptAssets.xxx'], hex(pos)
        data[pos] ^= 0xFF
    for a, b in ranges:  # байт любого окна или шага меняет хеш
        data[a] ^= 0xFF
        assert mkx_hvs.file_hash(data) != TOC['TRAIT_Raiden3_ScriptAssets.xxx'], hex(a)
        data[a] ^= 0xFF


def test_small_file_hashes_its_head():
    data = bytes(range(256)) * 10
    assert mkx_hvs.checked_ranges(data) == [(0, 2560 - 4)]


def test_ui_and_media_files_are_not_checked():
    assert not mkx_hvs.is_checked(r'..\Asset\UI_PS_TREMOR_SCRIPTASSETS.xxx')
    assert not mkx_hvs.is_checked(r'..\Movies\Intro.bik')
    assert mkx_hvs.is_checked(r'..\Asset\TRAIT_Raiden3_ScriptAssets.xxx')


def test_editable_from_is_the_first_chunk_past_the_checked_bytes():
    pkg = Package.load(os.path.join(BACKUP, 'TRAIT_Raiden3_ScriptAssets.xxx'))
    start = mkx_hvs.editable_from(pkg)
    i = next(i for i, c in enumerate(pkg.chunks) if c.uncomp_off == start)
    comp = [CHUNK_ENTRY.unpack_from(pkg.header, CHUNK_TABLE_OFF + k * CHUNK_ENTRY.size)[2] for k in (i - 1, i)]
    assert comp[0] < mkx_hvs.last_checked(pkg._file) <= comp[1]


def test_check_refuses_a_changed_window():
    orig = read('CHAR_Raiden_B.xxx')
    mkx_hvs.check(orig, orig, 'x')
    res = bytearray(orig)
    res[0x3000] ^= 1
    with pytest.raises(ValueError, match='сверяет при запуске'):
        mkx_hvs.check(orig, bytes(res), 'x')


def test_check_game_compares_asset_files_with_the_toc(tmp_path):
    data = bytearray(random.Random(1).randbytes(0x30000))
    (tmp_path / 'Asset').mkdir()
    (tmp_path / 'Asset' / 'A.xxx').write_bytes(data)
    (tmp_path / 'Asset' / 'UI_B.xxx').write_bytes(b'x' * 100)
    (tmp_path / 'X64TOCClear.txt').write_text(
        f'{len(data)} 0 {mkx_hvs.file_hash(data)} 0 77 ..\\Asset\\A.xxx 3\n100 0 1 0 77 ..\\Asset\\UI_B.xxx 3\n')
    (tmp_path / 'Skins' / 's').mkdir(parents=True)
    (tmp_path / 'Skins' / 's' / 'skin.json').write_text(json.dumps({'packages': {'A.xxx': {}, 'UI_B.xxx': {}}}))
    assert mkx_hvs.check_game(str(tmp_path)) == [('A.xxx', True), ('UI_B.xxx', True)]
    (tmp_path / 'Skins' / 's' / 'skin.json').write_text(json.dumps({'format': 2, 'files': {'A.xxx': {}}}))
    assert mkx_hvs.check_game(str(tmp_path)) == [('A.xxx', True)]
    data[0x3000] ^= 1
    (tmp_path / 'Asset' / 'A.xxx').write_bytes(data)
    assert mkx_hvs.check_game(str(tmp_path), ['A.xxx']) == [('A.xxx', False)]


@pytest.fixture(scope='module')
def raiden2():
    return Package.load(os.path.join(BACKUP, 'TRAIT_Raiden2_ScriptAssets.xxx'))


def test_frozen_bytes_of_raiden2(raiden2):
    ranges = mkx_hvs.frozen_ranges(raiden2)
    # Литералы в окнах и выход совпадений, команда которых задевает окно, — 141 783 байта (замер inwin.py); ещё 11 —
    # совпадение, чьи хвостовые литералы лежат в окне; 17 000 — источники, откуда копируют замороженные совпадения.
    assert sum(b - a for a, b in ranges) == 141_783 + 11 + 17_000
    assert ranges[-1][1] <= mkx_hvs.editable_from(raiden2)
    tables, objects = mkx_hvs.frozen_objects(raiden2)
    assert [t[1] for t in tables] == [0, 0, 0, 0]
    top = {f'{cls}:{name}': n for cls, name, n, size in objects[:4]}
    assert top == {'ShaderCache:SeekFreeShaderCache_1': 99_166, 'StaticMesh:RA_BodyLightning_WPOSphere_St': 25_357,
                   'Texture2D:RA_Lightning_Block_Pmsk': 20_305, 'AnimSequence:Brutality_Victory_Into': 13_841}
    a, b = ranges[0]
    assert mkx_hvs.is_frozen(raiden2, a - 1, a + 1) and not mkx_hvs.is_frozen(raiden2, a - 1, a)
    assert not mkx_hvs.is_frozen(raiden2, b, b + 100)


def test_frozen_bytes_of_char_raiden():
    p = Package.load(os.path.join(BACKUP, 'CHAR_Raiden_B.xxx'))
    tables, objects = mkx_hvs.frozen_objects(p)
    assert dict((t[0], t[1]) for t in tables)['таблица экспортов'] == 50_459
    assert [(o[1], o[2]) for o in objects] == [('SeekFreeShaderCache_0', 188_798)]
    assert sum(b - a for a, b in mkx_hvs.frozen_ranges(p)) == 50_459 + 188_798


def test_editing_any_frozen_byte_is_refused(raiden2, tmp_path):
    ranges = mkx_hvs.frozen_ranges(raiden2)
    rng = random.Random(2)
    for a, b in rng.sample(ranges, 25):
        pos = rng.randrange(a, b)
        raiden2.data[:] = raiden2._orig
        raiden2.data[pos] ^= 0x01
        with pytest.raises(ValueError, match='заморожены'):
            raiden2.save(tmp_path / 'x.xxx', target_size=len(raiden2._file))
    raiden2.data[:] = raiden2._orig


def test_frozen_command_line(capsys, monkeypatch):
    path = os.path.join(BACKUP, 'TRAIT_Raiden2_ScriptAssets.xxx')
    monkeypatch.setattr('sys.argv', ['mkx_hvs.py', '--frozen', path])
    assert mkx_hvs.main() == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == 'TRAIT_Raiden2_ScriptAssets.xxx: заморожено 158 794 байт распакованных данных; ' \
                     'без ограничений — с 0x24ff57'
    assert '      99 166      540 108  ShaderCache:SeekFreeShaderCache_1' in out
    assert any(line.endswith('таблица экспортов') for line in out)
