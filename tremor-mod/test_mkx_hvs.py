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
    data[0x3000] ^= 1
    (tmp_path / 'Asset' / 'A.xxx').write_bytes(data)
    assert mkx_hvs.check_game(str(tmp_path), ['A.xxx']) == [('A.xxx', False)]
