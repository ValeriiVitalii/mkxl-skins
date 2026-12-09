import os

import pytest

from mkx_package import Package

HERE = os.path.dirname(__file__)
BACKUP = os.path.join(HERE, 'backup', 'CHAR_Tremor_A.xxx')


@pytest.fixture(scope='module')
def pkg():
    return Package.load(BACKUP)


def test_load_sizes(pkg):
    assert len(pkg.chunks) == 212
    assert len(pkg.data) == 0xb82e + 0x6050b31
    assert pkg.names[0] == 'activate_gold_skin'
    assert len(pkg.names) == 3282


def test_texture_exports(pkg):
    diff = pkg.export('Tremor_A1_Diff')
    assert diff.class_name == 'Texture2D'
    assert (diff.offset, diff.size) == (0x3bae588, 0x555793)
    assert sum(e.class_name == 'Texture2D' for e in pkg.exports) == 21


def test_save_unchanged_is_identical(pkg, tmp_path):
    out = tmp_path / 'same.xxx'
    pkg.save(out)
    assert out.read_bytes() == open(BACKUP, 'rb').read()


def test_save_keeps_exact_size(tmp_path):
    p = Package.load(BACKUP)
    diff = p.export('Tremor_A1_Diff')
    p.data[diff.offset + 0x200:diff.offset + diff.size - 0x200] = os.urandom(diff.size - 0x400)
    out = tmp_path / 'same_size.xxx'
    p.save(out, target_size=os.path.getsize(BACKUP))
    assert os.path.getsize(out) == os.path.getsize(BACKUP)
    assert Package.load(out).data == p.data


def test_save_rejects_impossible_size(tmp_path):
    p = Package.load(BACKUP)
    p.data[p.chunks[50].uncomp_off] ^= 0xFF
    with pytest.raises(ValueError):
        p.save(tmp_path / 'small.xxx', target_size=os.path.getsize(BACKUP) // 2)


def test_save_modified_roundtrip(tmp_path):
    p = Package.load(BACKUP)
    off = p.chunks[100].uncomp_off + 0x12345
    p.data[off:off + 4] = b'TEST'
    out = tmp_path / 'mod.xxx'
    p.save(out)
    q = Package.load(out)
    assert q.data == p.data
    assert len(out.read_bytes()) % 0x10000 == 0
