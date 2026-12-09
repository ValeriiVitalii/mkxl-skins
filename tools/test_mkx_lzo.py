import os
import struct

import mkx_lzo

HERE = os.path.dirname(__file__)
BACKUP = os.path.join(HERE, 'backup', 'CHAR_Tremor_A.xxx')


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
