"""Compiled D3D11 shaders (DXBC) inside SeekFreeShaderCache exports: analysis and same-length code edits.

Colors a material bakes in as constants live in the shader code as immediate operands, out of reach of
material parameters. The game's refusals to start after shader edits (4.12 and 9.12) came from the start-up hash
(docs/skin-pitfalls.md, section 1), not from the code; on 10.12 it accepted edited code (raiden-lightning-test-*).
An edit keeps the blob length: the program is rewritten in place and both checksums are recomputed (the MD5
inside the DXBC and the CRC the cache keeps right after the blob).
"""
import re
import struct
from dataclasses import dataclass

IMM32_VEC4 = 0x00004002  # operand token: 4 components, type IMMEDIATE32
IMM32_SCALAR = 0x00004001  # operand token: 1 component, type IMMEDIATE32
OPCODE_CUSTOMDATA = 0x35
OPCODE_NOP = 0x3A
# add, and, div, eq, ge, lt, mad, min, max, mov, movc, mul, ne, or: lane c of the result reads lane c of each source.
ELEMENTWISE = {0x00, 0x01, 0x0E, 0x18, 0x1D, 0x31, 0x32, 0x33, 0x34, 0x36, 0x37, 0x38, 0x39, 0x3C}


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


def _crc_table():
    table = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) & 0xffffffff if c & 0x80000000 else (c << 1) & 0xffffffff
        table.append(c)
    return table


_CRC = _crc_table()


def code_crc(data):
    """The CRC a ShaderCache stores in the 4 bytes right after each blob (appMemCrc: CRC-32/BZIP2)."""
    c = 0xffffffff
    for b in bytes(data):
        c = ((c << 8) & 0xffffffff) ^ _CRC[(c >> 24) ^ b]
    return c ^ 0xffffffff


def program(data, blob):
    """(offset, tokens) of the SHDR/SHEX program; tokens[0] is the version, tokens[1] the length in tokens."""
    for tag, start, size in _chunks(data, blob):
        if tag in (b'SHDR', b'SHEX'):
            return start, list(struct.unpack_from(f'<{size // 4}I', data, start))
    raise ValueError(f'DXBC at {blob.offset:#x} has no SHDR/SHEX chunk')


def instructions(tokens):
    """The program after its version and length, split into instructions (lists of tokens)."""
    out, p = [], 2
    while p < len(tokens):
        tok = tokens[p]
        n = tokens[p + 1] if tok & 0x7ff == OPCODE_CUSTOMDATA else (tok >> 24) & 0x7f
        if n == 0:
            raise ValueError(f'zero-length instruction at token {p}')
        out.append(list(tokens[p:p + n]))
        p += n
    return out


@dataclass
class Operand:
    start: int  # token positions inside the instruction
    end: int
    type: int  # 0 temp, 1 input, 2 output, 4 immediate32, 6 sampler, 7 resource, 8 constant buffer
    comps: int  # 0, 1 or 4
    mode: int  # with 4 components: 0 write mask, 1 swizzle, 2 one selected component
    select: int  # the mask, the swizzle (2 bits per lane) or the component
    index: tuple  # register indices; None where an index is relative
    values: tuple  # immediate32 tokens
    extended: bool


def _operand(ins, p):
    tok, start = ins[p], p
    p += 1
    comps = (0, 1, 4, 0)[tok & 3]
    typ, extended = (tok >> 12) & 0xff, bool(tok >> 31)
    if extended:
        p += 1
    values, index = (), []
    if typ in (4, 5):  # immediate32 / immediate64
        n = comps * (1 if typ == 4 else 2)
        values, p = tuple(ins[p:p + n]), p + n
    else:
        for d in range((tok >> 20) & 3):
            rep = (tok >> (22 + 3 * d)) & 7
            if rep == 0:
                index.append(ins[p])
                p += 1
                continue
            index.append(None)
            p += {1: 2, 2: 0, 3: 1, 4: 2}[rep]
            if rep >= 2:
                p = _operand(ins, p).end
    return Operand(start, p, typ, comps, (tok >> 2) & 3, (tok >> 4) & 0xff, tuple(index), values, extended)


def operands(ins):
    """Operands of an ordinary instruction (not a declaration or custom data)."""
    p, more = 1, ins[0] >> 31
    while more:
        more, p = ins[p] >> 31, p + 1
    out = []
    while p < len(ins):
        out.append(_operand(ins, p))
        p = out[-1].end
    return out


def compact_immediates(ins, need):
    """Save at least need tokens without changing what the program computes; returns the tokens saved.

    An element-wise instruction reads lane c of an immediate for lane c of its result, so a 4-component immediate
    that holds one value in every lane the destination writes (l(1,1,1,1) for .x, l(2,2,2,0) for .xyz) is the
    same as the 1-component l(1) or l(2): 3 tokens shorter. A 1-component immediate is replicated to every lane;
    fxc itself writes one only for a 1-lane result (add r0.w, -r0.w, l(1)), so those go first and a wider result
    is shortened only if they are not enough.
    """
    candidates = []
    for k, w in enumerate(ins):
        if w[0] & 0x7ff not in ELEMENTWISE or w[0] >> 31:
            continue
        ops = operands(w)
        dest = ops[0]
        lanes = [c for c in range(4) if dest.select >> c & 1]
        if dest.comps != 4 or dest.mode != 0 or not lanes:
            continue
        out = w[:dest.end]
        for op in ops[1:]:
            part = w[op.start:op.end]
            if op.type == 4 and op.comps == 4 and not op.extended and len({op.values[c] for c in lanes}) == 1:
                part = [IMM32_SCALAR, op.values[lanes[0]]]
            out += part
        if len(out) < len(w):
            out[0] = (w[0] & ~(0x7f << 24)) | (len(out) << 24)
            candidates.append((len(lanes) > 1, k, out))
    saved = 0
    for _, k, out in sorted(candidates, key=lambda c: c[:2]):
        if saved >= need:
            break
        saved += len(ins[k]) - len(out)
        ins[k] = out
    return saved


def rewrite(pkg, blob, ins):
    """Write the instructions back in place of the program; the total length must not change. Recomputes the
    MD5 inside the DXBC and the cache's CRC after the blob."""
    start, tokens = program(pkg.data, blob)
    flat = tokens[:2] + [t for w in ins for t in w]
    if len(flat) != len(tokens):
        raise ValueError(f'DXBC at {blob.offset:#x}: program is {len(flat)} tokens, must stay {len(tokens)}')
    struct.pack_into(f'<{len(flat)}I', pkg.data, start, *flat)
    end = blob.offset + blob.size
    pkg.data[blob.offset + 4:blob.offset + 20] = checksum(pkg.data[blob.offset:end])
    struct.pack_into('<I', pkg.data, end, code_crc(pkg.data[blob.offset:end]))


OPCODE_MOV, OPCODE_RET = 0x36, 0x3E
OUTPUT0_XYZ = 0x00102072  # o0.xyz: 4 компоненты, маска xyz, тип OUTPUT, один индекс


def force_color(pkg, blob, rgb):
    """Проба цвета: перед последним ret пиксельного шейдера `mov o0.xyz, l(r, g, b, 0)`, всё, что он рисует, станет
    этим цветом. Так в игре видно, какой шейдер что рисует (docs/effect-search.md). Место дают сокращённые
    непосредственные операнды (compact_immediates), остаток — nop. Бросает ValueError, если места не хватило."""
    ins = instructions(program(pkg.data, blob)[1])
    last = max(k for k, w in enumerate(ins) if w[0] & 0x7ff == OPCODE_RET)
    new = [OPCODE_MOV | 8 << 24, OUTPUT0_XYZ, 0, IMM32_VEC4] + [struct.unpack('<I', struct.pack('<f', c))[0]
                                                               for c in (*rgb, 0.0)]
    ins.insert(last, new)
    saved = compact_immediates(ins, len(new))
    if saved < len(new):
        raise ValueError(f'DXBC at {blob.offset:#x}: {saved} free tokens, the probe needs {len(new)}')
    ins[last + 1:last + 1] = [[1 << 24 | OPCODE_NOP]] * (saved - len(new))
    rewrite(pkg, blob, ins)


_OPCODES = ('add and break breakc call callc case continue continuec cut default deriv_rtx deriv_rty discard div dp2 '
            'dp3 dp4 else emit emitthencut endif endloop endswitch eq exp frc ftoi ftou ge iadd if ieq ige ilt imad '
            'imax imin imul ine ineg ishl ishr itof label ld ld_ms log loop lt mad min max customdata mov movc mul ne '
            'nop not or resinfo ret retc round_ne round_ni round_pi round_z rsq sample sample_c sample_c_lz sample_l '
            'sample_d sample_b sqrt switch sincos udiv ult uge umul umad umax umin ushr utof xor').split()
_OPCODES_11 = dict(enumerate(
    'lod gather4 sample_pos sample_info _ _ _ _ _ emit_stream cut_stream emitthencut_stream interface_call bufinfo '
    'deriv_rtx_coarse deriv_rtx_fine deriv_rty_coarse deriv_rty_fine gather4_c gather4_po gather4_po_c rcp f32tof16 '
    'f16tof32 uaddc usubb countbits firstbit_hi firstbit_lo firstbit_shi ubfe ibfe bfi bfrev swapc'.split(), 0x6B))
_OPCODES_11.update(enumerate('ld_uav_typed store_uav_typed ld_raw store_raw ld_structured store_structured'.split(), 0xA2))
# Объявления (dcl_*) и фазы шейдера оболочки: в тексте не нужны, fxc печатает их до кода.
_DECLARATIONS = {*range(0x58, 0x6B), *range(0x70, 0x74), *range(0x8E, 0xA2), 0xCE}
_CONDITIONAL = {0x03, 0x05, 0x08, 0x0D, 0x1F, 0x3F}  # breakc callc continuec discard if retc: _z / _nz
_REGISTERS = {0: 'r', 1: 'v', 2: 'o', 3: 'x', 6: 's', 7: 't', 8: 'cb'}


def _immediate(bits):
    # Тип непосредственного операнда задаёт команда, а не токен. Денормалей и NaN в константах шейдеров не
    # бывает, поэтому такие биты — целое (сдвиг, индекс, маска), как их и печатает fxc.
    if 0 < bits < 0x800000 or bits & 0x7F800000 == 0x7F800000 and bits & 0x7FFFFF:
        return str(struct.unpack('<i', struct.pack('<I', bits))[0])
    return f"{struct.unpack('<f', struct.pack('<I', bits))[0]:g}"


def _operand_text(ins, op):
    if op.type == 4:
        text = 'l(' + ', '.join(_immediate(v) for v in op.values) + ')'
    else:
        idx = ['?' if i is None else str(i) for i in op.index]
        if op.type == 8 and len(idx) == 2:
            text = f'cb{idx[0]}[{idx[1]}]'
        else:
            text = _REGISTERS.get(op.type, f'T{op.type}_') + ''.join(idx[:1]) + ''.join(f'[{i}]' for i in idx[1:])
        if op.comps == 4:
            if op.mode == 0:
                text += '.' + ''.join('xyzw'[c] for c in range(4) if op.select >> c & 1)
            elif op.mode == 1:
                text += '.' + ''.join('xyzw'[op.select >> 2 * c & 3] for c in range(4))
            else:
                text += '.' + 'xyzw'[op.select & 3]
    modifier = ins[op.start + 1] >> 6 & 0xff if op.extended else 0
    if modifier & 2:
        text = f'|{text}|'
    return ('-' if modifier & 1 else '') + text


def disassemble(data, blob):
    """Программа шейдера текстом, по строке на инструкцию, без объявлений: `mad r0.xyz, cb0[141].xyzx, ...`.
    Чтобы читать, откуда цвет; имена — как у fxc, отступ — вложенность if/loop/switch."""
    out, depth = [], 0
    for w in instructions(program(data, blob)[1]):
        op = w[0] & 0x7ff
        if op == OPCODE_CUSTOMDATA:
            out.append('  ' * depth + '// customdata')
            continue
        if op in _DECLARATIONS:
            continue
        name = _OPCODES[op] if op < len(_OPCODES) else _OPCODES_11.get(op, f'op{op:#x}')
        if op in _CONDITIONAL:
            name += '_nz' if w[0] >> 18 & 1 else '_z'
        if w[0] >> 13 & 1:
            name += '_sat'
        if op in (0x12, 0x15, 0x16, 0x17):  # else endif endloop endswitch
            depth -= 1
        args = ', '.join(_operand_text(w, o) for o in operands(w))
        out.append('  ' * max(depth, 0) + name + (' ' + args if args else ''))
        if op in (0x12, 0x1F, 0x30, 0x4C):  # else if loop switch
            depth += 1
    return out
