"""Пробник пункта `glow`: что пиксельные шейдеры базовых материалов делают с Pmsk и откуда берётся свечение.

Шейдеры материала лежат в ShaderCache пакета Startup.xxx; кэш находится по GUID материала (байты 8..24 хвоста).
Номера в шейдере совпадают с порядком однородных выражений материала (glow_probe.uniforms): UniformPixelVector_k —
k-й вектор, PixelTexture2D_k — k-я текстура. Мини-дизассемблер SM4/5 прогоняет программу вперёд и для каждой
компоненты регистра хранит множество источников (каналы текстур, параметры); ветвления объединяются, поэтому
ответ «канал не доходит до выхода» надёжен, а «доходит» — оценка сверху.

Запуск: ../../../../.venv/bin/python glow_probe_dxbc.py
"""
import os
import re
import struct

from donor import GAME             # первым: добавляет корень проекта в путь импорта
import mkx_dxbc
from glow_probe import LIB, Objects, material_tail, uniforms
from mkx_package import Package

STARTUP = os.path.join(GAME, 'Startup.xxx')
MATERIALS = ('CHAR_Metal_MAT', 'CHAR_MetalGlow_MAT', 'CHAR_CostumeGlow_MAT', 'CHAR_SkinGlow_MAT')
PMSK = 'Pmsk'

OPS = {0: 'add', 1: 'and', 2: 'break', 3: 'breakc', 7: 'continue', 11: 'deriv_rtx', 12: 'deriv_rty', 13: 'discard',
       14: 'div', 15: 'dp2', 16: 'dp3', 17: 'dp4', 18: 'else', 21: 'endif', 22: 'endloop', 24: 'eq', 25: 'exp',
       26: 'frc', 27: 'ftoi', 28: 'ftou', 29: 'ge', 30: 'iadd', 31: 'if', 32: 'ieq', 33: 'ige', 34: 'ilt', 35: 'imad',
       36: 'imax', 37: 'imin', 38: 'imul', 39: 'ine', 40: 'ineg', 41: 'ishl', 42: 'ishr', 43: 'itof', 45: 'ld', 47: 'log',
       48: 'loop', 49: 'lt', 50: 'mad', 51: 'min', 52: 'max', 54: 'mov', 55: 'movc', 56: 'mul', 57: 'ne', 58: 'nop',
       59: 'not', 60: 'or', 61: 'resinfo', 62: 'ret', 63: 'retc', 64: 'round_ne', 65: 'round_ni', 66: 'round_pi',
       67: 'round_z', 68: 'rsq', 69: 'sample', 70: 'sample_c', 71: 'sample_c_lz', 72: 'sample_l', 73: 'sample_d',
       74: 'sample_b', 75: 'sqrt', 77: 'sincos', 79: 'ult', 80: 'uge', 85: 'ushr', 86: 'utof', 87: 'xor', 108: 'lod',
       109: 'gather4', 124: 'deriv_rtx_coarse', 125: 'deriv_rtx_fine', 126: 'deriv_rty_coarse', 127: 'deriv_rty_fine',
       134: 'bfi', 140: 'f32tof16', 141: 'f16tof32', 160: 'ld_raw', 167: 'ld_structured'}
DECLS = set(range(88, 107)) | {53}     # объявления и customdata: операндов-регистров в программе нет
NO_DEST = {'if', 'else', 'endif', 'loop', 'endloop', 'break', 'breakc', 'continue', 'discard', 'ret', 'retc', 'nop'}
SAMPLES = {'sample', 'sample_l', 'sample_b', 'sample_d', 'sample_c', 'sample_c_lz', 'ld', 'gather4'}
REG = {0: 'r', 1: 'v', 2: 'o', 3: 'x', 4: 'l', 6: 's', 7: 't', 8: 'cb'}


def _chunks(blob):
    for i in range(struct.unpack_from('<I', blob, 28)[0]):
        off = struct.unpack_from('<I', blob, 32 + 4 * i)[0]
        yield blob[off:off + 4], off + 8, struct.unpack_from('<I', blob, off + 4)[0]


def _cstr(b, at):
    return b[at:b.index(b'\0', at)].decode('latin-1')


def kind(blob):
    for tag, start, _ in _chunks(blob):
        if tag in (b'SHDR', b'SHEX'):
            return {0: 'ps', 1: 'vs'}.get(struct.unpack_from('<I', blob, start)[0] >> 16, '?')


def rdef(blob):
    """Привязки текстур {слот: имя} и имена компонент буферов констант {(буфер, регистр, компонента): имя}."""
    for tag, start, size in _chunks(blob):
        if tag != b'RDEF':
            continue
        r = blob[start:start + size]
        cb_count, cb_off, bind_count, bind_off = struct.unpack_from('<4I', r, 0)
        stride = 40 if (struct.unpack_from('<I', r, 16)[0] & 0xff00) >= 0x500 else 24   # у SM5 переменная длиннее
        tex, cbn, cbs = {}, {}, []
        for i in range(bind_count):
            name_off, typ, _, _, _, point, _, _ = struct.unpack_from('<8I', r, bind_off + 32 * i)
            if typ == 2:
                tex[point] = _cstr(r, name_off)
        for k in range(cb_count):
            name_off, vcount, voff = struct.unpack_from('<3I', r, cb_off + 24 * k)
            cbs.append(_cstr(r, name_off))
            for j in range(vcount):
                vn, vstart, vsize = struct.unpack_from('<3I', r, voff + stride * j)
                for q in range(0, max(vsize, 4), 4):
                    cbn[(k, (vstart + q) // 16, (vstart + q) % 16 // 4)] = _cstr(r, vn) + (f'.{"xyzw"[(vstart + q) % 16 // 4]}' if vsize <= 16 else f'+{q}')
        return tex, cbn, cbs
    return {}, {}, []


class Operand:
    def __init__(self, typ, idx, comps, mask, mods):
        self.typ, self.idx, self.comps, self.mask, self.mods = typ, idx, comps, mask, mods


def _operand(w, pos):
    tok = w[pos]
    pos += 1
    ncomp, mode, typ, dims = tok & 3, (tok >> 2) & 3, (tok >> 12) & 0xff, (tok >> 20) & 3
    reps = [(tok >> 22) & 7, (tok >> 25) & 7, (tok >> 28) & 7]
    mods = ''
    if tok >> 31:
        mods = {1: '-', 2: '|', 3: '-|'}.get((w[pos] >> 6) & 0xff, '')
        pos += 1
    comps, mask = None, None
    if ncomp == 2:
        if mode == 0:
            mask = [k for k in range(4) if (tok >> 4) >> k & 1]
            comps = mask
        elif mode == 1:
            comps = [(tok >> (4 + 2 * k)) & 3 for k in range(4)]
        else:
            comps = [(tok >> 4) & 3] * 4
    elif ncomp == 1:
        comps = [0, 0, 0, 0]
    idx = []
    for r in reps[:dims]:
        if r == 0:
            idx.append(w[pos])
            pos += 1
        elif r in (2, 3):
            base = 0
            if r == 3:
                base = w[pos]
                pos += 1
            _, pos = _operand(w, pos)
            idx.append(('rel', base))
        else:
            raise ValueError(f'индекс операнда вида {r}')
    if typ == 4:                       # непосредственное значение
        pos += 4 if ncomp == 2 else 1
        comps = None
    return Operand(typ, idx, comps, mask, mods), pos


def decode(blob):
    for tag, start, size in _chunks(blob):
        if tag in (b'SHDR', b'SHEX'):
            w = struct.unpack_from('<%dI' % (size // 4), blob, start)
    pos, out = 2, []
    while pos < len(w):
        tok = w[pos]
        opc = tok & 0x7ff
        length = w[pos + 1] if opc == 53 else (tok >> 24) & 0x7f
        if length == 0:
            break
        if opc in DECLS or opc not in OPS:
            pos += length
            continue
        q, ext = pos + 1, tok >> 31
        while ext:
            ext = w[q] >> 31
            q += 1
        ops = []
        while q < pos + length:
            o, q = _operand(w, q)
            ops.append(o)
        out.append((OPS[opc], ops))
        pos += length
    return out


def trace(blob):
    """Прогон программы вперёд: [(номер, операция, операнды, {(рег, номер, компонента): источники})], имена."""
    tex, cbn, _ = rdef(blob)
    state, depth, log = {}, 0, []

    def origin(op, c):
        if op.typ == 0:
            return state.get(('r', op.idx[0], c), frozenset())
        if op.typ == 3:
            return state.get(('x', op.idx[0], c), frozenset())
        if op.typ == 8:
            a, b = op.idx[0], op.idx[1]
            return frozenset({f'cb{a}[rel]' if isinstance(b, tuple) else cbn.get((a, b, c), f'cb{a}[{b}]')})
        return frozenset()

    for n, (name, ops) in enumerate(decode(blob)):
        if name in ('if', 'loop'):
            depth += 1
        elif name in ('endif', 'endloop'):
            depth -= 1
        if name in NO_DEST:
            log.append((n, name, ops, {}))
            continue
        dests, srcs = (ops[:2], ops[2:]) if name == 'sincos' else (ops[:1], ops[1:])
        res = {}
        for dst in dests:
            if dst.typ not in (0, 2, 3) or dst.mask is None:
                continue
            for c in dst.mask:
                if name in SAMPLES:
                    t = srcs[1]
                    o = frozenset({f'{tex.get(t.idx[0], t.idx[0])}.{"xyzw"[t.comps[c]]}'})
                elif name in ('dp2', 'dp3', 'dp4'):
                    o = frozenset().union(*[origin(s, s.comps[j]) for s in srcs if s.comps for j in range(int(name[-1]))])
                else:
                    o = frozenset().union(*[origin(s, s.comps[c]) for s in srcs if s.comps])
                key = (REG[dst.typ], dst.idx[0], c)
                res[key] = o | state.get(key, frozenset()) if depth else o
        state.update(res)
        log.append((n, name, ops, res))
    return log, state, tex, cbn


def caches_of(startup, guid):
    return [e for e in startup.exports if e.class_name == 'ShaderCache'
            and re.search(re.escape(guid), bytes(startup.data[e.offset:e.offset + e.size]))]


def pixel_shaders(startup, cache, n_tex, n_vec):
    """Пиксельные шейдеры кэша, у которых столько же текстур и векторов, сколько у материала."""
    for b in mkx_dxbc.blobs(startup, cache):
        blob = bytes(startup.data[b.offset:b.offset + b.size])
        if kind(blob) != 'ps':
            continue
        tex, cbn, cbs = rdef(blob)
        names = {re.split(r'[.+]', v)[0] for v in cbn.values()}
        if sum(1 for t in tex.values() if t.startswith('PixelTexture2D')) == n_tex and \
                sum(1 for v in names if v.startswith('UniformPixelVector_')) == n_vec:
            yield b.offset - cache.offset, blob


def glow_mask(log, cbn, glow_vec):
    """Первое умножение на GLOW_Color: что стоит во втором множителе (каналы текстур)."""
    for n, name, ops, res in log:
        if name not in ('mul', 'mad'):
            continue
        hit = [o for o in ops[1:3] if o.typ == 8 and not isinstance(o.idx[1], tuple)
               and any(cbn.get((o.idx[0], o.idx[1], c), '').startswith(glow_vec) for c in (o.comps or [0]))]
        if hit:
            other = [o for o in ops[1:3] if o is not hit[0]][0]
            if other.typ == 0:
                return n, sorted(x for c in other.comps for x in _last_write(log, n, other.idx[0], c) if x.startswith('Pixel'))
            return n, []
    return None, []


def _last_write(log, before, reg, comp):
    for n, name, ops, res in reversed(log[:before]):
        if ('r', reg, comp) in res:
            return res[('r', reg, comp)]
    return frozenset()


def main():
    startup = Package.load(STARTUP)
    objs = Objects(startup)
    for mat in MATERIALS:
        i = objs.index(LIB + mat)
        tail = material_tail(startup, i)
        vec, _, texs = uniforms(startup, tail)
        vec_names = [v[1] if v[0] == 'VectorParameter' else v[0] for v in vec]
        tex_names = [t[1] if t[0] == 'TextureParameter' else t[0] for t in texs]
        pmsk = f'PixelTexture2D_{tex_names.index(PMSK)}'
        diff = f'PixelTexture2D_{tex_names.index("DiffuseMap")}'
        caches = caches_of(startup, tail[8:24])
        print(f'== {mat}: {pmsk} = Pmsk, {diff} = DiffuseMap; кэши {[c.name for c in caches]}')
        glow = f'UniformPixelVector_{vec_names.index("GLOW_Color")}' if 'GLOW_Color' in vec_names else None
        seen = 0
        for cache in caches:
            for at, blob in pixel_shaders(startup, cache, len(tex_names), len(vec_names)):
                log, state, tex, cbn = trace(blob)
                outputs = frozenset().union(*[o for k, o in state.items() if k[0] == 'o'])
                used = {ch: f'{pmsk}.{ch}' in outputs for ch in 'xyzw'}
                line = f'   шейдер {cache.name}+{at:#x}: каналы Pmsk, доходящие до выхода: ' + \
                       ''.join(ch.upper() if used[ch] else '-' for ch in 'xyzw')
                if glow:
                    n, mask = glow_mask(log, cbn, glow)
                    line += f'; GLOW_Color ({glow}) умножается в строке {n} на {mask}'
                print(line)
                seen += 1
                if seen >= 3:
                    break
            if seen >= 3:
                break
        if not seen:
            print('   подходящих пиксельных шейдеров не найдено')


if __name__ == '__main__':
    main()
