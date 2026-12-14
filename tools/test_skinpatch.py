import json
import os
import random
import struct

import pytest

import inject
import skinpatch

HERE = os.path.dirname(__file__)
BACKUP_CHAR = os.path.join(inject.BACKUP_DIR, 'CHAR_Tremor_A.xxx')
V2_DIR = os.path.join(HERE, '..', 'heroes', 'tremor', 'skins', 'saved', 'v2-obsidian-bronze-main_option-bordo-graphite')
V2_SPEC = json.load(open(os.path.join(V2_DIR, 'skin.json')))


def synthetic():
    src = bytes(random.Random(1).getrandbits(8) for _ in range(200_000))
    res = bytearray(src)
    res[5000:6000] = b'\x07' * 1000
    res[90_000:94_096] = bytes(4096)
    return src, bytes(res)


def test_roundtrip_on_synthetic_data():
    src, res = synthetic()
    patch = skinpatch.make_patch(src, res)
    assert skinpatch.apply_patch(src, patch) == res
    assert len(patch) < 20_000


def test_roundtrip_when_result_is_longer_than_source():
    src, res = synthetic()
    res += b'tail' * 100
    assert skinpatch.apply_patch(src, skinpatch.make_patch(src, res)) == res


def test_package_blocks_of_tremor_costume():
    data = open(BACKUP_CHAR, 'rb').read()
    blocks = skinpatch.package_blocks(data)
    assert len(blocks) == 791
    assert all(a[0] + a[1] <= b[0] for a, b in zip(blocks, blocks[1:]))
    assert blocks[-1][0] + blocks[-1][1] <= len(data)


def test_package_blocks_rejects_other_files():
    with pytest.raises(ValueError):
        skinpatch.package_blocks(bytes(4096))


def test_patch_of_real_costume_reuses_original_blocks(tmp_path):
    out = tmp_path / 'CHAR_Tremor_A.xxx'
    inject.build(BACKUP_CHAR, V2_SPEC['CHAR_Tremor_A'], V2_DIR, str(out))
    src, res = open(BACKUP_CHAR, 'rb').read(), out.read_bytes()
    patch = skinpatch.make_patch(src, res)
    assert skinpatch.apply_patch(src, patch) == res
    assert len(patch) < 25 * 2**20


def damaged(kind):
    src, res = synthetic()
    patch = bytearray(skinpatch.make_patch(src, res))
    if kind == 'magic':
        patch[:4] = b'XXXX'
    elif kind == 'version':
        struct.pack_into('<I', patch, 4, 3)
    elif kind == 'source_size':
        src = src[:-1]
    elif kind == 'copy_out_of_range':
        patch = bytearray(struct.pack('<4sIQQ', b'MKXP', 1, len(src), 100)
                          + b'\x01' + struct.pack('<QI', len(src) - 10, 100) + b'\x00')
    elif kind == 'truncated':
        patch = patch[:-1]
    elif kind == 'truncated_data':
        patch = bytearray(struct.pack('<4sIQQ', b'MKXP', 1, len(src), 100) + b'\x02' + struct.pack('<I', 100) + b'ab')
    elif kind == 'result_size':
        struct.pack_into('<Q', patch, 16, len(res) + 1)
    elif kind == 'unknown_op':
        patch = bytearray(struct.pack('<4sIQQ', b'MKXP', 1, len(src), 0) + b'\x09\x00')
    elif kind == 'trailing_bytes':
        patch += b'\x00'
    elif kind in ('pool_in_version_1', 'pool_out_of_range'):
        patch = bytearray(struct.pack('<4sIQQ', b'MKXP', 1 if kind == 'pool_in_version_1' else 2, len(src), 10)
                          + b'\x04' + struct.pack('<QI', 0, 10) + b'\x00')
    return src, bytes(patch)


@pytest.mark.parametrize('kind', ['magic', 'version', 'source_size', 'copy_out_of_range', 'truncated',
                                  'truncated_data', 'result_size', 'unknown_op', 'trailing_bytes',
                                  'pool_in_version_1', 'pool_out_of_range'])
def test_apply_rejects_bad_patches(kind):
    src, patch = damaged(kind)
    with pytest.raises(ValueError):
        skinpatch.apply_patch(src, patch)


def test_patches_share_recompressed_blocks_through_the_pool(tmp_path):
    """Два скина с одной и той же текстурой: её блоки в общем складе один раз, в самих патчах — только раскладка."""
    out = tmp_path / 'CHAR_Tremor_A.xxx'
    inject.build(BACKUP_CHAR, V2_SPEC['CHAR_Tremor_A'], V2_DIR, str(out))
    src, res = open(BACKUP_CHAR, 'rb').read(), out.read_bytes()
    pool = skinpatch.Pool()
    first = skinpatch.make_patch(src, res, pool)
    size = len(pool.data)
    second = skinpatch.make_patch(src, res, pool)
    assert first == second and len(pool.data) == size
    assert len(first) < 64 * 1024 < size < 25 * 2**20
    assert struct.unpack_from('<I', first, 4)[0] == 2
    assert skinpatch.apply_patch(src, first, pool.data) == res
    with pytest.raises(ValueError):
        skinpatch.apply_patch(src, first)


def test_patch_that_needs_no_pool_stays_version_1():
    src, res = synthetic()
    assert skinpatch.make_patch(src, res, skinpatch.Pool()) == skinpatch.make_patch(src, res)
