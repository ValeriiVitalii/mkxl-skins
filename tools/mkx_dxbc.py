"""Compiled D3D11 shaders (DXBC) inside SeekFreeShaderCache exports: read-only analysis.

Colors a material bakes in as constants live in the shader code as immediate operands, out of reach of
material parameters. Do not patch them: even with the DXBC checksum fixed the game refuses to start
("check the integrity of the MKX game cache"), so such objects get another material instead.
"""
import re
import struct
from dataclasses import dataclass

IMM32_VEC4 = 0x00004002  # operand token: 4 components, type IMMEDIATE32
OPCODE_CUSTOMDATA = 0x35


@dataclass
class Blob:
    offset: int  # absolute offset of 'DXBC' in pkg.data
    size: int


@dataclass
class Immediate:
    offset: int  # absolute offset of the first float
    values: tuple
    shader_type: str  # 'ps' or 'vs'


def blobs(pkg, exp):
    data = pkg.data
    out = []
    for m in re.finditer(b'DXBC', bytes(data[exp.offset:exp.offset + exp.size])):
        pos = exp.offset + m.start()
        size = struct.unpack_from('<I', data, pos + 24)[0]
        if struct.unpack_from('<I', data, pos + 20)[0] == 1 and 32 < size <= exp.offset + exp.size - pos:
            out.append(Blob(pos, size))
    return out


def _chunks(data, blob):
    count = struct.unpack_from('<I', data, blob.offset + 28)[0]
    for i in range(count):
        off = blob.offset + struct.unpack_from('<I', data, blob.offset + 32 + 4 * i)[0]
        yield bytes(data[off:off + 4]), off + 8, struct.unpack_from('<I', data, off + 4)[0]


def immediates(pkg, blob):
    """Every 4-component float immediate in the shader program."""
    data = pkg.data
    out = []
    for tag, start, size in _chunks(data, blob):
        if tag not in (b'SHDR', b'SHEX'):
            continue
        version = struct.unpack_from('<I', data, start)[0]
        kind = 'ps' if version >> 16 == 0 else 'vs' if version >> 16 == 1 else str(version >> 16)
        total = struct.unpack_from('<I', data, start + 4)[0]
        pos, end = start + 8, start + 4 * total
        while pos < end:
            tok = struct.unpack_from('<I', data, pos)[0]
            opcode = tok & 0x7ff
            if opcode == OPCODE_CUSTOMDATA:
                length = struct.unpack_from('<I', data, pos + 4)[0]
            else:
                length = (tok >> 24) & 0x7f
            if length == 0:
                break
            if opcode != OPCODE_CUSTOMDATA:
                for q in range(pos + 4, pos + 4 * length - 16, 4):
                    if struct.unpack_from('<I', data, q)[0] == IMM32_VEC4:
                        out.append(Immediate(q + 4, struct.unpack_from('<4f', data, q + 4), kind))
            pos += 4 * length
    return out


def _md5_transform(state, block):
    import math
    s = [7, 12, 17, 22] * 4 + [5, 9, 14, 20] * 4 + [4, 11, 16, 23] * 4 + [6, 10, 15, 21] * 4
    k = [int(abs(math.sin(i + 1)) * 2 ** 32) & 0xffffffff for i in range(64)]
    m = struct.unpack('<16I', block)
    a, b, c, d = state
    for i in range(64):
        if i < 16:
            f, g = (b & c) | (~b & d), i
        elif i < 32:
            f, g = (d & b) | (~d & c), (5 * i + 1) % 16
        elif i < 48:
            f, g = b ^ c ^ d, (3 * i + 5) % 16
        else:
            f, g = c ^ (b | ~d), (7 * i) % 16
        f = (f + a + k[i] + m[g]) & 0xffffffff
        a, d, c = d, c, b
        b = (b + ((f << s[i]) | (f >> (32 - s[i])))) & 0xffffffff
    return [(x + y) & 0xffffffff for x, y in zip(state, (a, b, c, d))]


def checksum(data):
    """DXBC container checksum of a whole blob (the 16 bytes stored at offset 4)."""
    body = bytes(data[20:])
    n = len(body)
    bits = n * 8
    state = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476]
    full = n & ~63
    for i in range(0, full, 64):
        state = _md5_transform(state, body[i:i + 64])
    last = body[full:]
    tail_marker = struct.pack('<I', (bits >> 2) | 1)
    if len(last) >= 56:
        block = last + b'\x80' + b'\0' * (63 - len(last))
        state = _md5_transform(state, block)
        state = _md5_transform(state, struct.pack('<I', bits) + b'\0' * 56 + tail_marker)
    else:
        block = struct.pack('<I', bits) + last + b'\x80'
        block += b'\0' * (60 - len(block)) + tail_marker
        state = _md5_transform(state, block)
    return struct.pack('<4I', *state)
