import os
import struct

import pytest

import mkx_lzo

HERE = os.path.dirname(__file__)
BACKUP = os.path.join(HERE, 'backup', 'CHAR_Tremor_A.xxx')
PACKAGES = ['CHAR_Raiden_B.xxx', 'CHAR_Tremor_A.xxx', 'Char_Raiden_B_ScriptAssets.xxx', 'Char_Tremor_A_ScriptAssets.xxx',
            'TRAIT_Raiden1_ScriptAssets.xxx', 'TRAIT_Raiden2_ScriptAssets.xxx', 'TRAIT_Raiden3_ScriptAssets.xxx',
            'TRAIT_TREMOR3_SCRIPTASSETS.xxx']


def test_roundtrip_random():
    for size in (0, 1, 3, 4, 17, 18, 19, 238, 239, 255 + 18, 255 * 3 + 18, 0x20000):
        data = os.urandom(size)
        assert mkx_lzo.decompress(mkx_lzo.compress(data), size) == data, size


def test_real_block():
    d = open(BACKUP, 'rb').read()
    o = 0xcc0e
    _, bs, cs, us = struct.unpack_from('<QQQQ', d, o)
    comp, uncomp = struct.unpack_from('<QQ', d, o + 32)
    n = (us + bs - 1) // bs
    p = o + 32 + 16 * n
    out = mkx_lzo.decompress(d[p:p + comp], uncomp)
    assert len(out) == 0x20000
    assert out.startswith(b'\x13\x00\x00\x00activate_gold_skin')


def _pinned_blocks(names=None):
    """(пакет, блок, сжатые байты, данные) для блоков, которые начинаются до последнего проверяемого байта."""
    import mkx_hvs
    from mkx_package import Package
    folder = os.path.join(HERE, 'backup')
    for name in names or PACKAGES:
        pkg = Package.load(os.path.join(folder, name))
        last = mkx_hvs.last_checked(pkg._file)
        for b in pkg.layout():
            if b.pos < last:
                yield name, b, pkg.chunks[b.chunk].payloads[b.index], bytes(pkg.data[b.out:b.out + b.unc])


def test_parse_then_assemble_gives_the_original_stream():
    count = 0
    for name, b, raw, data in _pinned_blocks():
        cmds = mkx_lzo.parse(raw)
        assert cmds[-1].kind == 'end' and cmds[-1].end == len(raw)
        assert sum(c.length for c in cmds) == len(data)
        # Компрессор игры не пишет первую серию байтом 17+L: состояние первой команды повторяет его выбор.
        assert mkx_lzo.assemble(data, mkx_lzo.matches(cmds), state=cmds[0].state) == raw, (name, b)
        count += 1
    assert count == 153


def test_parse_positions():
    data = b'abcdefgh' * 40 + b'xyz'
    src = mkx_lzo.compress(data)
    cmds = mkx_lzo.parse(src)
    out = bytearray()
    for c in cmds:
        assert c.out == len(out)
        if c.kind == 'lit':
            out += src[c.lit:c.lit + c.length]
        elif c.kind == 'match':
            for _ in range(c.length):
                out.append(out[-c.dist])
    assert bytes(out) == data


@pytest.fixture(scope='module')
def block():
    name, b, raw, data = next(x for x in _pinned_blocks(['TRAIT_Raiden2_ScriptAssets.xxx']) if x[1].chunk == 3)
    return raw, data


def test_fit_gives_exact_length(block):
    raw, data = block
    cmds = mkx_lzo.parse(mkx_lzo.compress(data))
    plan, state = mkx_lzo.matches(cmds), cmds[0].state
    least = len(mkx_lzo.assemble(data, plan, state=state))
    assert least < len(raw)
    for size in (least, least + 1, least + 2, least + 3, (least + len(raw)) // 2, len(raw), len(raw) + 1,
                 len(raw) + 2, len(raw) + 3):
        out = mkx_lzo.fit(data, plan, size, state=state)
        assert len(out) == size
        assert mkx_lzo.decompress(out, len(data)) == data
    with pytest.raises(ValueError, match='плотное сжатие'):
        mkx_lzo.fit(data, plan, least - 1, state=state)


def test_fit_on_the_original_parse_only_grows(block):
    raw, data = block
    cmds = mkx_lzo.parse(raw)
    assert mkx_lzo.fit(data, mkx_lzo.matches(cmds), len(raw), state=cmds[0].state) == raw
    out = mkx_lzo.fit(data, mkx_lzo.matches(cmds), len(raw) + 5, state=cmds[0].state)
    assert len(out) == len(raw) + 5 and mkx_lzo.decompress(out, len(data)) == data


def test_assemble_refuses_short_literals_without_a_match():
    with pytest.raises(ValueError):
        mkx_lzo.assemble(b'abc', [], state=0)
    assert mkx_lzo.decompress(mkx_lzo.assemble(b'abc', []), 3) == b'abc'


def test_refit_keeps_the_pinned_bytes(block):
    raw, data = block
    keep = [(0x4f85, 0x7a00)]  # окно TRAIT_Raiden2 внутри этого блока
    assert mkx_lzo.refit(raw, data, keep) == raw
    frozen = mkx_lzo.frozen(raw, keep)
    assert frozen and all(a < b for a, b in frozen)
    edited = bytearray(data)
    pos = next(p for p in range(0x100, len(data)) if not any(a <= p < b for a, b in frozen) and data[p])
    edited[pos] ^= 0xFF
    out = mkx_lzo.refit(raw, edited, keep)
    assert len(out) == len(raw) and out[0x4f85:0x7a00] == raw[0x4f85:0x7a00]
    assert mkx_lzo.decompress(out, len(data)) == edited
    a, b = frozen[len(frozen) // 2]
    edited = bytearray(data)
    edited[a] ^= 0xFF
    with pytest.raises(mkx_lzo.FrozenError, match='заморожены') as e:
        mkx_lzo.refit(raw, edited, keep)
    assert e.value.start <= a < e.value.end or 'источник' in e.value.reason
