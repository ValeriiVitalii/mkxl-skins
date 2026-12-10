import os
import struct

import pytest

import mkx_dxbc
from mkx_package import Package

HERE = os.path.dirname(__file__)
TRAIT3 = os.path.join(HERE, 'backup', 'TRAIT_TREMOR3_SCRIPTASSETS.xxx')
GREEN = (3.0, 5.0, 4.0)


@pytest.fixture(scope='module')
def original():
    return Package.load(TRAIT3)


def all_blobs(pkg):
    return [b for e in pkg.exports if e.class_name == 'ShaderCache' for b in mkx_dxbc.blobs(pkg, e)]


def colors(pkg, blob):
    return [tuple(v for v in im.values if v != 0) for im in mkx_dxbc.immediates(pkg, blob)]


def stored_checksum(pkg, blob):
    return bytes(pkg.data[blob.offset + 4:blob.offset + 20])


def test_checksum_matches_every_original_shader(original):
    shaders = all_blobs(original)
    assert len(shaders) > 100
    for b in shaders:
        assert mkx_dxbc.checksum(original.data[b.offset:b.offset + b.size]) == stored_checksum(original, b)


def test_immediates_find_the_crystal_color(original):
    with_green = [b for b in all_blobs(original) if GREEN in colors(original, b)]
    assert len(with_green) == 8


def stored_crc(pkg, blob):
    return struct.unpack_from('<I', pkg.data, blob.offset + blob.size)[0]


def test_code_crc_matches_every_original_shader(original):
    for b in all_blobs(original):
        assert mkx_dxbc.code_crc(original.data[b.offset:b.offset + b.size]) == stored_crc(original, b)


def program_of(pkg, blob):
    return mkx_dxbc.instructions(mkx_dxbc.program(pkg.data, blob)[1])


def test_operands_span_every_elementwise_instruction(original):
    count = 0
    for b in all_blobs(original):
        for w in program_of(original, b):
            if w[0] & 0x7ff in mkx_dxbc.ELEMENTWISE:
                assert mkx_dxbc.operands(w)[-1].end == len(w)
                count += 1
    assert count > 10000


def written_immediates(w):
    """Opcode and, per source operand, the immediate values in the lanes the destination writes."""
    ops = mkx_dxbc.operands(w)
    lanes = [c for c in range(4) if ops[0].select >> c & 1]
    return w[0] & 0x7ff, [tuple(op.values[c] if op.comps == 4 else op.values[0] for c in lanes)
                          for op in ops[1:] if op.type == 4]


def test_compact_immediates_keeps_what_the_program_computes(original):
    blob = all_blobs(original)[0]
    before = program_of(original, blob)
    ins = [list(w) for w in before]
    saved = mkx_dxbc.compact_immediates(ins, 8)
    assert saved >= 8
    assert len(ins) == len(before)
    changed = [(a, b) for a, b in zip(before, ins) if a != b]
    assert changed and sum(len(a) - len(b) for a, b in changed) == saved
    for a, b in changed:
        assert written_immediates(a) == written_immediates(b)
        assert mkx_dxbc.operands(b)[-1].end == len(b) == b[0] >> 24 & 0x7f


def lanes_written(w):
    return bin(mkx_dxbc.operands(w)[0].select).count('1')


def test_compact_immediates_takes_one_lane_results_first(original):
    wide_needed = 0
    for blob in all_blobs(original):
        before = program_of(original, blob)
        ins = [list(w) for w in before]
        mkx_dxbc.compact_immediates(ins, 6)
        widths = [lanes_written(a) for a, b in zip(before, ins) if a != b]
        if max(widths, default=1) == 1:
            continue
        wide_needed += 1
        rest = [list(w) for w in ins]
        mkx_dxbc.compact_immediates(rest, 10 ** 6)
        left = [lanes_written(a) for a, b in zip(ins, rest) if a != b]
        assert 1 not in left, f'{blob.offset:#x}: wide results shortened while one-lane ones remain'
    assert wide_needed


def test_rewrite_keeps_the_length_and_fixes_both_checksums():
    pkg = Package.load(TRAIT3)
    blob = all_blobs(pkg)[0]
    ins = program_of(pkg, blob)
    with pytest.raises(ValueError, match='must stay'):
        mkx_dxbc.rewrite(pkg, blob, ins[:-1])
    saved = mkx_dxbc.compact_immediates(ins, 1)
    ins += [[1 << 24 | mkx_dxbc.OPCODE_NOP]] * saved
    old = bytes(pkg.data[blob.offset:blob.offset + blob.size])
    mkx_dxbc.rewrite(pkg, blob, ins)
    new = bytes(pkg.data[blob.offset:blob.offset + blob.size])
    assert new != old and len(new) == len(old)
    assert mkx_dxbc.checksum(new) == new[4:20] and mkx_dxbc.code_crc(new) == stored_crc(pkg, blob)


def test_force_color_paints_everything_the_pixel_shader_draws():
    pkg = Package.load(TRAIT3)
    blob = next(b for b in all_blobs(pkg) if mkx_dxbc.program(pkg.data, b)[1][0] >> 16 == 0)  # пиксельный
    before = program_of(pkg, blob)
    mkx_dxbc.force_color(pkg, blob, (0.0, 1.0, 0.5))
    after = program_of(pkg, blob)
    ops = [w[0] & 0x7ff for w in after]
    last = max(k for k, op in enumerate(ops) if op == mkx_dxbc.OPCODE_RET)
    k = max(k for k, op in enumerate(ops[:last]) if op == mkx_dxbc.OPCODE_MOV)
    assert all(op == mkx_dxbc.OPCODE_NOP for op in ops[k + 1:last])
    probe = mkx_dxbc.operands(after[k])
    assert probe[0].type == 2 and probe[0].select == 0b0111  # o0.xyz
    assert [struct.unpack('<f', struct.pack('<I', v))[0] for v in probe[1].values] == [0.0, 1.0, 0.5, 0.0]
    assert ops[:k] + ops[last:] == [w[0] & 0x7ff for w in before]  # остальное — те же инструкции
    data = bytes(pkg.data[blob.offset:blob.offset + blob.size])
    assert mkx_dxbc.checksum(data) == data[4:20] and mkx_dxbc.code_crc(data) == stored_crc(pkg, blob)


def test_disassemble_reads_like_fxc(original):
    for blob in (b for b in all_blobs(original) if GREEN in colors(original, b)):
        lines = mkx_dxbc.disassemble(original.data, blob)
        # Цвет кристалла непосредственным операндом, в тех дорожках, что пишет команда.
        assert any('l(3, 5, 0, 4), cb1[17]' in line or 'l(3, 5, 4, 0), cb1[17]' in line for line in lines)
    lines = [line for b in all_blobs(original) for line in mkx_dxbc.disassemble(original.data, b)]
    assert not any(line.lstrip().startswith(('dcl_', 'op0x')) for line in lines)
    assert any(line.lstrip().startswith('ushr ') and line.endswith(', l(24)') for line in lines)  # целое — целым
    assert any(' -r' in line or ' -cb' in line for line in lines)  # отрицание операнда
    assert any(line.startswith('  ') for line in lines)  # отступ внутри if/loop
