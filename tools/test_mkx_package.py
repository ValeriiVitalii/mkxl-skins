import os
import random

import numpy as np
import pytest

import mkx_hvs
import mkx_lzo
import mkx_material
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


RAIDEN2 = os.path.join(HERE, 'backup', 'TRAIT_Raiden2_ScriptAssets.xxx')


@pytest.fixture(scope='module')
def raiden2():
    return Package.load(RAIDEN2)


def _reset(p):
    p.data[:] = p._orig
    return p


def _saved(p, tmp_path, name='out.xxx'):
    out = tmp_path / name
    p.save(out, target_size=len(p._file))
    res = out.read_bytes()
    assert len(res) == len(p._file)
    assert mkx_hvs.file_hash(res) == mkx_hvs.file_hash(p._file)
    assert Package.load(out).data == p.data
    return np.flatnonzero(np.frombuffer(res, np.uint8) != np.frombuffer(p._file, np.uint8))


def _window_block(p):
    """Блок, сжатые байты которого задевают проверяемые диапазоны, его разбор и закреплённые диапазоны."""
    ranges = mkx_hvs.checked_ranges(p._file)
    b = next(b for b in p.layout() if b.chunk == 4 and b.index == 0)
    keep = mkx_hvs.clip(ranges, b.pos, b.pos + b.size)
    assert keep
    raw = p.chunks[b.chunk].payloads[b.index]
    return b, mkx_lzo.parse(raw), mkx_lzo.frozen(raw, keep)


def test_save_unchanged_pinned_package_is_identical(raiden2, tmp_path):
    _reset(raiden2).save(tmp_path / 'same.xxx')
    assert (tmp_path / 'same.xxx').read_bytes() == raiden2._file


def test_edit_between_windows_keeps_the_hash(raiden2, tmp_path):
    p = _reset(raiden2)
    b = next(b for b in p.layout() if b.out <= 0x1afb89 < b.out + b.unc)
    assert (b.chunk, b.index, b.pos, b.pos + b.size) == (4, 1, 0x7966a, 0x84649)
    assert b.pos < mkx_hvs.last_checked(p._file) and not mkx_hvs.clip(mkx_hvs.checked_ranges(p._file), b.pos,
                                                                       b.pos + b.size)
    p.data[0x1afb89:0x1afb89 + 64] = bytes(range(64))
    diff = _saved(p, tmp_path)
    assert len(diff) and b.pos <= diff[0] and diff[-1] < b.pos + b.size


def test_edit_of_free_literals_in_a_window_block_is_in_place(raiden2, tmp_path):
    p = _reset(raiden2)
    b, cmds, frozen = _window_block(p)
    sources = mkx_lzo.merge([(c.out - c.dist, c.out - c.dist + c.length) for c in cmds if c.kind == 'match'])
    c, k = next((c, k) for c in cmds if c.kind == 'lit' and c.lit > c.start for k in range(c.length)
                if not any(a <= c.out + k < e for a, e in frozen + sources))
    p.data[b.out + c.out + k] ^= 0x5A
    diff = _saved(p, tmp_path)
    assert list(diff) == [b.pos + c.lit + k]


def test_edit_breaking_matches_in_a_window_block(raiden2, tmp_path):
    p = _reset(raiden2)
    b, cmds, frozen = _window_block(p)
    keep = mkx_hvs.clip(mkx_hvs.checked_ranges(p._file), b.pos, b.pos + b.size)
    # Совпадение перед окном: его участок перекодируется, а окно остаётся дословно.
    c = next(c for c in cmds if c.kind == 'match' and c.length >= 8 and c.end < keep[0][0] - 64
             and not any(a < c.out + c.length and e > c.out for a, e in frozen))
    p.data[b.out + c.out:b.out + c.out + 4] = bytes(x ^ 0xFF for x in p.data[b.out + c.out:b.out + c.out + 4])
    diff = _saved(p, tmp_path)
    assert len(diff) > 1 and b.pos <= diff[0] and diff[-1] < b.pos + b.size


def test_edit_of_a_frozen_literal_is_refused(raiden2, tmp_path):
    p = _reset(raiden2)
    b, cmds, frozen = _window_block(p)
    keep = mkx_hvs.clip(mkx_hvs.checked_ranges(p._file), b.pos, b.pos + b.size)
    c = next(c for c in cmds if c.kind == 'lit' and keep[0][0] <= c.lit and c.lit + c.length <= keep[0][1])
    p.data[b.out + c.out] ^= 0xFF
    with pytest.raises(ValueError, match=f'байты пакета \\[{b.out + c.out:#x}, .*заморожены'):
        p.save(tmp_path / 'x.xxx', target_size=len(p._file))
    assert not (tmp_path / 'x.xxx').exists()


@pytest.mark.parametrize('name', ['TRAIT_Raiden2_ScriptAssets.xxx', 'TRAIT_TREMOR3_SCRIPTASSETS.xxx'])
def test_random_edits_never_break_the_hash(name, tmp_path):
    p = Package.load(os.path.join(HERE, 'backup', name))
    limit = mkx_hvs.editable_from(p)
    objects = [e for e in p.exports if e.size >= 64 and e.offset + e.size <= limit]
    rng = random.Random(7)
    refused = []
    for _ in range(20):
        _reset(p)
        while True:
            e = rng.choice(objects)
            n = rng.choice((1, 4, 16, 64))
            a = rng.randrange(e.offset, e.offset + e.size - n)
            if not mkx_hvs.is_frozen(p, a, a + n):
                break
        p.data[a:a + n] = rng.randbytes(n)
        try:
            p.save(tmp_path / 'r.xxx', target_size=len(p._file))
        except ValueError as err:
            refused.append(str(err))
            continue
        res = (tmp_path / 'r.xxx').read_bytes()
        assert len(res) == len(p._file) and mkx_hvs.file_hash(res) == mkx_hvs.file_hash(p._file), hex(a)
        assert Package.load(tmp_path / 'r.xxx').data == p.data, hex(a)
    assert len(refused) <= 2, refused


def test_untouched_pinned_blocks_are_never_recompressed(raiden2, tmp_path, monkeypatch):
    p = _reset(raiden2)
    last = mkx_hvs.last_checked(p._file)
    pinned = {bytes(p.data[b.out:b.out + b.unc]) for b in p.layout() if b.pos < last}
    seen = []
    real = mkx_lzo.compress
    monkeypatch.setattr(mkx_lzo, 'compress', lambda data, best=True: seen.append(bytes(data)) or real(data, best))
    e = max((e for e in p.exports if e.offset >= mkx_hvs.editable_from(p)), key=lambda e: e.size)
    p.data[e.offset:e.offset + e.size] = random.Random(3).randbytes(e.size)
    with pytest.raises(ValueError, match='package needs'):
        p.save(tmp_path / 'big.xxx', target_size=len(p._file))
    assert seen and not any(s in pinned for s in seen)


def test_object_path_runs_up_the_outers(pkg):
    for i, e in enumerate(pkg.exports):
        assert pkg.object_path(i + 1).split('.')[-1] == e.name
    lib = 'MaterialLibraries.CHAR_MaterialLibrary.Textures.CHAR_Grey'
    assert pkg.object_path(mkx_material.import_ref(pkg, lib)) == lib
