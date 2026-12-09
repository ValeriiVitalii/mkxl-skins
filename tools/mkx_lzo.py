"""LZO1X: сжатие и распаковка (библиотека C), разбор потока на команды и сборка потока точной длины.

Сборка точной длины нужна для блоков, сжатые байты которых игра сверяет при запуске (mkx_hvs): изменённый блок
обязан занять ровно столько же байт, а команды в проверяемых диапазонах — остаться дословно. Формат команд — по
декодеру в lzo1x.c.
"""
import bisect
import ctypes
import os
import subprocess
from typing import NamedTuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, 'lzo1x.c')
_LIB = os.path.join(_HERE, 'liblzo1x.dylib')
_BREW = '/opt/homebrew'


def _load():
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        subprocess.run(['cc', '-O2', '-shared', '-fPIC', f'-I{_BREW}/include', f'-L{_BREW}/lib',
                        '-llzo2', '-o', _LIB, _SRC], check=True)
    lib = ctypes.CDLL(_LIB)
    for fn in (lib.lzo1x_dec, lib.lzo1x_comp):
        fn.restype = ctypes.c_long
    lib.lzo1x_dec.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.lzo1x_comp.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return lib


_lib = _load()


def decompress(src: bytes, out_len: int) -> bytes:
    buf = ctypes.create_string_buffer(out_len)
    n = _lib.lzo1x_dec(src, len(src), buf, out_len)
    if n < 0:
        raise ValueError(f'LZO stream is corrupt (code {n})')
    if n != out_len:
        raise ValueError(f'LZO produced {n} bytes, expected {out_len}')
    return buf.raw


def compress(data: bytes, best: bool = True) -> bytes:
    cap = len(data) + len(data) // 16 + 64 + 3
    buf = ctypes.create_string_buffer(cap)
    n = _lib.lzo1x_comp(data, len(data), buf, cap, 1 if best else 0)
    if n < 0:
        raise RuntimeError(f'LZO compression failed (code {n})')
    return buf.raw[:n]


# Состояние декодера — сколько литералов стоит прямо перед командой: 0 (после совпадения без хвоста), 1–3, 4 (серия
# от четырёх). От него зависит смысл байта команды меньше 16. FIRST — начало потока: первая серия пишется байтом 17+L.
FIRST = -1
ANY = frozenset(range(5))
END = b'\x11\x00\x00'
MAX_DIST = 0xBFFF


class Command(NamedTuple):
    kind: str  # 'lit', 'match' или 'end'
    start: int  # [start, end) в сжатом потоке вместе с заголовком
    end: int
    out: int  # начало в распакованных данных
    length: int
    dist: int = 0
    lit: int = 0  # где в потоке лежат байты литералов; у 1–3 литералов после совпадения заголовка нет: lit == start
    state: int = 0  # состояние декодера перед командой
    wide: bool = False  # совпадение записано длинной командой, хотя влезало в двухбайтную


class FrozenError(ValueError):
    """Новые данные расходятся с командой, которую нельзя менять. start, end — распакованные байты блока."""

    def __init__(self, start, end, reason):
        super().__init__(f'распакованные байты [{start:#x}, {end:#x}) заморожены: {reason}')
        self.start, self.end, self.reason = start, end, reason


def _extended(src, ip, base):
    """Длина с продолжением: каждый нулевой байт добавляет 255, последний ненулевой — своё значение."""
    v = base
    while src[ip] == 0:
        v += 255
        ip += 1
    return v + src[ip], ip + 1


def _narrow(n, dist, state):
    """Влезает ли совпадение в двухбайтную команду (M1 или M2) в этом состоянии."""
    if n == 2:
        return state in (1, 2, 3) and dist <= 0x400
    return (3 <= n <= 8 and dist <= 0x800) or (n == 3 and state == 4 and 0x800 < dist <= 0xC00)


def parse(src):
    """Команды потока LZO1X по порядку; последняя — конец потока. ValueError, если поток битый или после конца
    есть байты."""
    cmds = []
    ip = op = 0
    state = FIRST
    try:
        if src[0] > 17:
            t = src[0] - 17
            cmds.append(Command('lit', 0, 1 + t, 0, t, lit=1, state=FIRST))
            ip, op = 1 + t, t
            state = t if t < 4 else 4
        else:  # компрессор игры пишет и первую серию обычным заголовком, как после совпадения
            state = 0
        while True:
            i0 = ip
            t = src[ip]
            ip += 1
            if t < 16 and state == 0:
                if t == 0:
                    t, ip = _extended(src, ip, 15)
                t += 3
                cmds.append(Command('lit', i0, ip + t, op, t, lit=ip, state=0))
                ip += t
                op += t
                state = 4
                continue
            if t < 16:
                nxt = t & 3
                if state != 4:
                    m, n = 1 + (t >> 2) + (src[ip] << 2), 2
                else:
                    m, n = 1 + 0x800 + (t >> 2) + (src[ip] << 2), 3
                ip += 1
            elif t >= 64:
                nxt = t & 3
                m, n = 1 + ((t >> 2) & 7) + (src[ip] << 3), (t >> 5) + 1
                ip += 1
            elif t >= 32:
                n = (t & 31) + 2
                if n == 2:
                    n, ip = _extended(src, ip, 33)
                v = src[ip] | (src[ip + 1] << 8)
                ip += 2
                m, nxt = 1 + (v >> 2), v & 3
            else:
                n = (t & 7) + 2
                if n == 2:
                    n, ip = _extended(src, ip, 9)
                v = src[ip] | (src[ip + 1] << 8)
                ip += 2
                m, nxt = ((t & 8) << 11) + (v >> 2), v & 3
                if m == 0:
                    cmds.append(Command('end', i0, ip, op, 0, state=state))
                    break
                m += 0x4000
            if m > op:
                raise ValueError(f'LZO: совпадение на {i0:#x} ссылается до начала данных')
            wide = ip - i0 > 2 and _narrow(n, m, state)
            cmds.append(Command('match', i0, ip, op, n, m, state=state, wide=wide))
            op += n
            state = nxt
            if nxt:
                cmds.append(Command('lit', ip, ip + nxt, op, nxt, lit=ip, state=0))
                ip += nxt
                op += nxt
    except IndexError:
        raise ValueError('LZO: поток оборван') from None
    if ip != len(src):
        raise ValueError(f'LZO: после конца потока ещё {len(src) - ip} байт')
    return cmds


def matches(cmds):
    """Разбор для сборки: совпадения [(pos, n, dist, wide)], литералы — промежутки между ними."""
    return [(c.out, c.length, c.dist, c.wide) for c in cmds if c.kind == 'match']


def _ext(v):
    z = (v - 1) // 255
    return b'\0' * z + bytes([v - 255 * z])


def _run_header(n):
    return bytes([n - 3]) if n <= 18 else b'\0' + _ext(n - 18)


def _put_lits(out, data, a, b, state, pending):
    """Записать литералы data[a:b]; вернуть состояние после них. pending — байт своего совпадения перед ними,
    куда пишется число 1–3 литералов, или -1, если перед участком чужая (неизменяемая) команда."""
    n = b - a
    if n < 0:
        raise ValueError('совпадения перекрываются')
    if n == 0:
        if state == FIRST:
            raise ValueError('поток не может начаться совпадением')
        return state
    if state == FIRST and n <= 238:
        out.append(17 + n)
        out += data[a:b]
        return n if n < 4 else 4
    if n < 4:
        if pending < 0:
            raise ValueError('1–3 литерала пишутся только сразу после своего совпадения')
        out[pending] |= n
        out += data[a:b]
        return n
    if state not in (0, FIRST):
        raise ValueError('серия литералов возможна только после совпадения без хвостовых литералов')
    out += _run_header(n)
    out += data[a:b]
    return 4


def _put_match(out, n, dist, wide, state):
    """Записать команду совпадения; вернуть индекс байта, в младшие биты которого пишется число хвостовых литералов."""
    d = dist - 1
    i = len(out)
    if not 1 <= dist <= MAX_DIST or n < 2:
        raise ValueError(f'совпадение {n} байт на расстоянии {dist:#x} не записать')
    if n == 2:
        if not _narrow(n, dist, state):
            raise ValueError('совпадение в 2 байта возможно только после 1–3 литералов и ближе 0x400')
        out += bytes(((d & 3) << 2, d >> 2))
        return i
    if not wide and _narrow(n, dist, state):
        if dist > 0x800:  # M1 после длинной серии литералов: всегда 3 байта на расстоянии 0x801–0xC00
            d -= 0x800
            out += bytes(((d & 3) << 2, d >> 2))
        else:
            out += bytes((((n - 1) << 5) | ((d & 7) << 2), d >> 3))
        return i
    if dist <= 0x4000:
        out += bytes((32 | (n - 2),)) if n <= 33 else b'\x20' + _ext(n - 33)
    else:
        d = dist - 0x4000
        hi = 8 if d >= 0x4000 else 0
        d &= 0x3FFF
        out += bytes((16 | hi | (n - 2),)) if n <= 9 else bytes((16 | hi,)) + _ext(n - 9)
    i = len(out)
    out += bytes(((d << 2) & 0xFF, d >> 6))
    return i


def _emit(data, plan, start, end, state, final):
    out = bytearray()
    pending = -1
    cur = start
    for pos, n, dist, wide in plan:
        state = _put_lits(out, data, cur, pos, state, pending)
        pending = _put_match(out, n, dist, wide, state)
        state = 0
        cur = pos + n
    state = _put_lits(out, data, cur, end, state, pending)
    if final:
        out += END
    return out, state


def assemble(data, plan, start=0, end=None, state=FIRST, final=True, exit=ANY):
    """Поток для data[start:end] по разбору plan (совпадения из matches). state — состояние декодера на входе:
    FIRST — первая серия пишется байтом 17+L, 0 — обычным заголовком (дословно собрать разобранный поток:
    state=cmds[0].state). final — дописать конец потока, exit — допустимые состояния на выходе.
    ValueError, если разбор так не записать."""
    out, st = _emit(data, plan, start, len(data) if end is None else end, state, final)
    if st not in exit:
        raise ValueError(f'на выходе участка состояние {st}, нужно {sorted(exit)}')
    return bytes(out)


def _gap(n, first, entry):
    """(байт заголовка, состояние после) для n литералов перед совпадением или в конце участка; None — не записать.
    Повторяет _put_lits без записи."""
    if first and entry == FIRST:
        if n == 0:
            return None
        if n <= 238:
            return 1, (n if n < 4 else 4)
        return len(_run_header(n)), 4
    if n == 0:
        return 0, (entry if first else 0)
    if n < 4:
        return None if first else (0, n)
    if first and entry != 0:
        return None
    return len(_run_header(n)), 4


def _match_len(n, dist, wide, state):
    """Длина команды совпадения (повторяет _put_match); None — не записать."""
    if n == 2:
        return 2 if _narrow(n, dist, state) else None
    if n < 2 or not 1 <= dist <= MAX_DIST:
        return None
    if not wide and _narrow(n, dist, state):
        return 2
    if dist <= 0x4000:
        return 3 if n <= 33 else 3 + len(_ext(n - 33))
    return 3 if n <= 9 else 3 + len(_ext(n - 9))


class _Plan:
    """Разбор участка с длинами по кускам «литералы + совпадение» — чтобы считать, что даст правка, не собирая поток."""

    def __init__(self, plan, start, end, entry, final, exit):
        self.m = [list(x) for x in plan]
        self.start, self.end, self.entry, self.final, self.exit = start, end, entry, final, exit

    def gap(self, i):
        return self.m[i][0] - (self.m[i - 1][0] + self.m[i - 1][1] if i else self.start)

    def tail(self):
        return self.end - (self.m[-1][0] + self.m[-1][1] if self.m else self.start)

    def unit(self, i, n, first):
        """(длина куска «n литералов + совпадение i», состояние перед совпадением) или None."""
        g = _gap(n, first, self.entry)
        if g is None:
            return None
        pos, ln, dist, wide = self.m[i]
        ml = _match_len(ln, dist, wide, g[1])
        return None if ml is None else (g[0] + n + ml, g[1])

    def tail_len(self, n, first):
        g = _gap(n, first, self.entry)
        if g is None or g[1] not in self.exit:
            return None
        return g[0] + n + (len(END) if self.final else 0)

    def size(self):
        """(длина потока или None, индексы совпадений, которые можно удлинить на байт)."""
        total, widen = 0, []
        for i, (pos, n, dist, wide) in enumerate(self.m):
            u = self.unit(i, self.gap(i), i == 0)
            if u is None:
                return None, []
            total += u[0]
            if n >= 3 and not wide and _narrow(n, dist, u[1]):
                widen.append(i)
        t = self.tail_len(self.tail(), not self.m)
        return (None, []) if t is None else (total + t, widen)

    def drop_delta(self, i):
        """На сколько удлинится поток, если совпадение i записать литералами; None — так нельзя."""
        merged = self.gap(i) + self.m[i][1] + (self.gap(i + 1) if i + 1 < len(self.m) else self.tail())
        old = self.unit(i, self.gap(i), i == 0)
        if i + 1 < len(self.m):
            old2, new = self.unit(i + 1, self.gap(i + 1), False), self.unit(i + 1, merged, i == 0)
            old2, new = old2 and old2[0], new and new[0]
        else:
            old2, new = self.tail_len(self.tail(), False), self.tail_len(merged, i == 0)
        if old is None or old2 is None or new is None:
            return None
        return new - old[0] - old2

    def cut_delta(self, i, k):
        """На сколько удлинится поток, если от совпадения i отрезать k последних байт в литералы; None — нельзя."""
        n = self.m[i][1]
        if n - k < 3:
            return None
        last = i + 1 == len(self.m)

        def length():
            u = self.unit(i, self.gap(i), i == 0)
            v = self.tail_len(self.tail(), False) if last else self.unit(i + 1, self.gap(i + 1), False)
            v = v[0] if isinstance(v, tuple) else v
            return None if u is None or v is None else u[0] + v

        old = length()
        self.m[i][1] = n - k
        new = length()
        self.m[i][1] = n
        return None if old is None or new is None else new - old

    def widen_lost(self, i):
        """Сколько удлиняемых совпадений пропадёт, если записать литералами совпадение i (оно само и, возможно,
        следующее: M1 после длинной серии превращается в M3)."""
        lost = 0
        u = self.unit(i, self.gap(i), i == 0)
        pos, n, dist, wide = self.m[i]
        if n >= 3 and not wide and _narrow(n, dist, u[1]):
            lost += 1
        if i + 1 < len(self.m):
            pos2, n2, dist2, wide2 = self.m[i + 1]
            before = self.unit(i + 1, self.gap(i + 1), False)[1]
            merged = self.gap(i) + n + self.gap(i + 1)
            after = self.unit(i + 1, merged, i == 0)[1]
            ok = n2 >= 3 and not wide2
            lost += (ok and _narrow(n2, dist2, before)) - (ok and _narrow(n2, dist2, after))
        return lost


def fit(data, plan, size, start=0, end=None, state=FIRST, final=True, exit=ANY):
    """Поток для data[start:end] длиной ровно size байт по разбору plan (параметры — как у assemble).

    Сначала двухбайтные совпадения переписываются трёхбайтной командой M3 (+1 байт каждое); если их не хватает,
    совпадения превращаются в литералы. ValueError, если разбор не записать, если он сам длиннее size или если
    добрать точную длину не вышло.
    """
    end = len(data) if end is None else end
    p = _Plan(plan, start, end, state, final, exit)
    while True:
        cur, widen = p.size()
        if cur is None:
            assemble(data, [tuple(x) for x in p.m], start, end, state, final, exit)  # бросит с причиной
            raise AssertionError('разбор записывается, но длина не посчитана')
        need = size - cur
        if need < 0:
            raise ValueError(f'даже плотное сжатие участка занимает {cur} байт, а место — {size}')
        if need <= len(widen):
            for i in widen[:need]:
                p.m[i][3] = True
            out = assemble(data, [tuple(x) for x in p.m], start, end, state, final, exit)
            if len(out) != size:
                raise AssertionError(f'подсчёт длины разошёлся со сборкой: {len(out)} != {size}')
            return out
        # Соседние совпадения в одном проходе не трогаются: тогда приращения складываются точно.
        drop, left, spare = set(), need, len(widen)
        for i in range(len(p.m)):
            if left <= spare:
                break
            if i - 1 in drop:
                continue
            d = p.drop_delta(i)
            if d is None or d < 1 or d > left:
                continue
            drop.add(i)
            left -= d
            spare -= p.widen_lost(i)
        if drop:
            p.m = [x for i, x in enumerate(p.m) if i not in drop]
            continue
        # Выбрасывать нечего: каждое совпадение даёт больше, чем осталось добрать. Добираем по байту, отрезая
        # хвосты совпадений в литералы; приращение считается по текущему разбору, поэтому правки идут подряд.
        left = need
        for i in range(len(p.m)):
            for k in (3, 2, 1):
                d = p.cut_delta(i, k)
                if d is not None and 1 <= d <= left:
                    p.m[i][1] -= k
                    left -= d
                    break
            if not left:
                break
        if left == need:
            raise ValueError(f'не удалось добрать участок до {size} байт: не хватает {need - len(widen)}')


def _valid(data, pos, n, dist):
    return pos >= dist and data[pos:pos + n] == data[pos - dist:pos - dist + n]


def _find_from(data, pos, limit, short):
    """Самое длинное совпадение, которое начинается с pos и кончается не дальше limit: (n, dist) или None.
    short — годится и совпадение в 2 байта ближе 0x400 (после 1–3 литералов)."""
    best = None
    for seed, max_dist in ((3, MAX_DIST), (2, 0x400) if short else (0, 0)):
        if not seed or pos + seed > limit:
            continue
        key = data[pos:pos + seed]
        lo = max(0, pos - max_dist)
        hi = pos + seed - 1
        for _ in range(64):
            s = data.rfind(key, lo, hi)
            if s < 0:
                break
            n = seed
            while pos + n < limit and data[s + n] == data[pos + n]:
                n += 1
            if best is None or n > best[0]:
                best = (n, pos - s)
            hi = s + seed - 1
        if best:
            return best
    return None


def _find_to(data, end, first):
    """Самое длинное совпадение не короче 3 байт, которое кончается ровно на end и начинается не раньше first:
    (pos, n, dist) или None."""
    if end - first < 3:
        return None
    key = data[end - 3:end]
    lo, hi = max(0, end - 3 - MAX_DIST), end - 1
    best = None
    for _ in range(64):
        s = data.rfind(key, lo, hi)
        if s < 0:
            break
        n = 3
        while end - n > first and s + 3 - n > 0 and data[s + 2 - n] == data[end - 1 - n]:
            n += 1
        if best is None or n > best[1]:
            best = (end - n, n, end - 3 - s)
        hi = s + 2
    return best


def _insert(plan, pos, n, dist):
    """Вставить совпадение [pos, pos+n), обрезав пересекающиеся с ним; обрезки короче 3 байт — в литералы."""
    out = []
    for p, ln, d, w in plan:
        if p + ln <= pos or p >= pos + n:
            out.append((p, ln, d, w))
            continue
        if p < pos and pos - p >= 3:
            out.append((p, pos - p, d, False))
        if p + ln > pos + n and p + ln - pos - n >= 3:
            out.append((pos + n, p + ln - pos - n, d, False))
    out.append((pos, n, dist, False))
    out.sort()
    return out


def _legal(plan, start, entry):
    """Убрать совпадения в 2 байта, которые в своём состоянии не записать (после правки границ участка)."""
    while True:
        out, cur, first, bad = [], start, True, False
        for p, n, d, w in plan:
            if n == 2:
                g = _gap(p - cur, first, entry)
                if g is None or not _narrow(n, d, g[1]):
                    bad = True
                    continue
            out.append((p, n, d, w))
            cur, first = p + n, False
        if not bad:
            return out
        plan = out


def _cut(plan, start, end):
    """Совпадения разбора plan, обрезанные по [start, end): обрезки короче 3 байт уходят в литералы."""
    i = max(0, bisect.bisect_left(plan, (start,)) - 1)
    out = []
    for p, n, d, _ in plan[i:]:
        if p >= end:
            break
        a, b = max(p, start), min(p + n, end)
        if b - a >= 3 or (b - a == n == 2):
            out.append((a, b - a, d, False))
    return out


def _patch(data, plan, best, start, end, radius):
    """Разбор plan участка [start, end), в котором совпадения, неверные для data, и всё в radius байт от них
    заменено разбором best."""
    holes = [(max(start, p - radius), min(end, p + n + radius)) for p, n, d, _ in plan if not _valid(data, p, n, d)]
    for _ in range(2):  # дыры расширяются до границ задетых совпадений, а слившиеся дыры могут задеть новые
        holes = merge(holes)
        cover = [(p, p + n) for p, n, _, _ in plan if any(p < b and p + n > a for a, b in holes)]
        holes = merge(holes + cover)
    out = [m for m in plan if not any(m[0] < b and m[0] + m[1] > a for a, b in holes)]
    for a, b in holes:
        out += _cut(best, a, b)
    return sorted(out)


def _fix_start(data, plan, start, end, entry):
    """Начало участка: после 1–3 литералов или серии литералов (entry 1–4) сразу идёт совпадение; после совпадения
    без хвоста (entry 0) литералов либо нет, либо не меньше четырёх."""
    lead = (plan[0][0] if plan else end) - start
    if entry in (1, 2, 3, 4) and lead:
        found = _find_from(data, start, end, entry != 4)
        if found is None:
            raise ValueError(f'участок обязан начаться совпадением, а для байт с {start:#x} его нет')
        plan = _insert(plan, start, *found)
    elif entry == 0 and 0 < lead < 4:
        found = _find_from(data, start, end, False)
        if found:
            plan = _insert(plan, start, *found)
        else:
            while plan and plan[0][0] - start < 4:
                plan = plan[1:]
    return plan


def _fix_end(data, plan, start, end, exit):
    """Конец участка: столько литералов, сколько ждёт следующая (неизменяемая) команда."""
    tail = end - (plan[-1][0] + plan[-1][1] if plan else start)
    if exit == {0} and tail:
        found = _find_to(data, end, start)
        if found is None:
            raise ValueError(f'участок обязан кончиться совпадением на {end:#x}, а его нет')
        plan = _insert(plan, *found)
    elif exit == {4}:
        while plan and tail < 4:
            p, n, d, w = plan[-1]
            if n - (4 - tail) >= 3:
                plan[-1] = (p, n - (4 - tail), d, False)
            else:
                plan = plan[:-1]
            tail = end - (plan[-1][0] + plan[-1][1] if plan else start)
    elif exit == {1, 2, 3} and not 1 <= tail <= 3:
        if tail == 0 and plan and plan[-1][1] >= 4:
            p, n, d, w = plan[-1]
            plan[-1] = (p, n - 1, d, False)
        else:
            for k in (1, 2, 3):
                found = _find_to(data, end - k, end - tail if tail else start)
                if found:
                    break
            else:
                raise ValueError(f'участок обязан кончиться 1–3 литералами перед {end:#x}, а совпадения для этого нет')
            plan = _insert(plan, *found)
    return plan


def _fix_edges(data, plan, start, end, entry, exit):
    """Подогнать края разбора к состоянию декодера на входе участка и к тому, что ждёт следующая команда."""
    plan = _fix_start(data, _legal(plan, start, entry), start, end, entry)
    plan = _fix_end(data, plan, start, end, exit)
    plan = _fix_start(data, plan, start, end, entry)  # правка конца могла убрать первое совпадение
    return _legal(plan, start, entry)


def _units(cmds):
    """Куски потока, которые закрепляются целиком: совпадение с его 1–3 литералами, серия литералов, конец.
    [(первая команда, последняя команда)]."""
    out = []
    for i, c in enumerate(cmds):
        if c.kind == 'lit' and c.lit == c.start and out:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def _pinned(cmds, keep):
    """Номера кусков (_units), сжатые байты которых задевают диапазоны keep."""
    keep = sorted(keep)
    starts = [a for a, _ in keep]
    units = _units(cmds)
    out = set()
    for k, (i, j) in enumerate(units):
        a, b = cmds[i].start, cmds[j].end
        r = bisect.bisect_right(starts, b - 1) - 1
        while r >= 0 and keep[r][1] > a:
            if keep[r][0] < b:
                out.add(k)
                break
            r -= 1
    return units, out


def _lit_in_keep(c, keep):
    """Части литералов команды c, лежащие в keep: [(a, b)] в координатах потока."""
    out = []
    for ka, kb in keep:
        a, b = max(ka, c.lit), min(kb, c.lit + c.length)
        if a < b:
            out.append((a, b))
    return out


def frozen(src, keep):
    """Распакованные байты блока src, которые нельзя менять, если сжатые байты в keep [(a, b)] должны остаться
    теми же: литералы внутри keep, выход совпадений закреплённых команд и источник, из которого они копируют.
    Отсортированные непересекающиеся [(a, b)]."""
    cmds = parse(src)
    units, pinned = _pinned(cmds, keep)
    out = []
    for k in sorted(pinned):
        i, j = units[k]
        for c in cmds[i:j + 1]:
            if c.kind == 'match':
                out += [(c.out, c.out + c.length), (c.out - c.dist, c.out - c.dist + c.length)]
            elif c.kind == 'lit':
                out += [(c.out + a - c.lit, c.out + b - c.lit) for a, b in _lit_in_keep(c, keep)]
    return merge(out)


def merge(ranges):
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _need(src, c):
    """Состояния, в которых декодер прочтёт команду c так же, как в исходном потоке."""
    if c.kind == 'lit':
        return frozenset((0,))
    if src[c.start] < 16:
        return frozenset((1, 2, 3)) if c.state in (1, 2, 3) else frozenset((4,))
    return ANY


def refit(src, data, keep=()):
    """Поток той же длины, что src, который распаковывается в data; сжатые байты src в диапазонах keep [(a, b)]
    остаются теми же.

    Команды, задевающие keep, не меняются: их совпадения обязаны быть верны для data, а литералы внутри keep — равны
    data (иначе FrozenError). Участки между ними сначала переписываются на месте (все прежние совпадения верны —
    меняются только байты литералов), иначе перекодируются ровно в прежнюю длину: прежний разбор, где окрестности
    сломанных совпадений взяты из LZO1X-999, а если не влезло — весь участок из LZO1X-999 (иначе ValueError).
    """
    data = bytes(data)
    cmds = parse(src)
    keep = sorted((a, b) for a, b in keep if a < b)
    units, pinned = _pinned(cmds, keep)
    out = bytearray(src)
    old = None

    def rewrite_lits(c):
        out[c.lit:c.lit + c.length] = data[c.out:c.out + c.length]

    for k in sorted(pinned):
        i, j = units[k]
        for c in cmds[i:j + 1]:
            if c.kind == 'match' and not _valid(data, c.out, c.length, c.dist):
                if old is None:
                    old = decompress(src, len(data))
                a, b = c.out, c.out + c.length
                what = ('изменены' if data[a:b] != old[a:b]
                        else f'изменён их источник [{a - c.dist:#x}, {b - c.dist:#x})')
                raise FrozenError(a, b, f'{what}, а команда совпадения лежит в проверяемых байтах')
            if c.kind == 'lit':
                for a, b in _lit_in_keep(c, keep):
                    if src[a:b] != data[c.out + a - c.lit:c.out + b - c.lit]:
                        o = c.out + a - c.lit
                        raise FrozenError(o, o + b - a, 'литералы лежат в проверяемых байтах')
                rewrite_lits(c)

    best = None
    k = 0
    while k < len(units):
        if k in pinned:
            k += 1
            continue
        k2 = k
        while k2 + 1 < len(units) and k2 + 1 not in pinned:
            k2 += 1
        seg = cmds[units[k][0]:units[k2][1] + 1]
        cs, ce = seg[0].start, seg[-1].end
        us, ue = seg[0].out, seg[-1].out + seg[-1].length
        if all(c.kind != 'match' or _valid(data, c.out, c.length, c.dist) for c in seg):
            for c in seg:
                if c.kind == 'lit':
                    rewrite_lits(c)
        else:
            if best is None:
                best = matches(parse(compress(data)))
            final = seg[-1].kind == 'end'
            exit = ANY if final else _need(src, cmds[units[k2][1] + 1])
            entry = seg[0].state
            own = matches(seg)
            # Сначала прежний разбор с перекодированными окрестностями сломанных совпадений: правка остаётся
            # местной, а там, где исходный компрессор сжал лучше LZO1X-999, только так и влезает. Потом весь участок.
            for radius in (0, 256, 4096, 32768, None):
                plan = _cut(best, us, ue) if radius is None else _patch(data, own, best, us, ue, radius)
                try:
                    out[cs:ce] = fit(data, _fix_edges(data, plan, us, ue, entry, exit), ce - cs, us, ue, entry,
                                     final, exit)
                    break
                except ValueError as e:
                    err = e
            else:
                raise ValueError(f'участок блока [{us:#x}, {ue:#x}) не перекодировать в {ce - cs} байт: {err}')
        k = k2 + 1

    out = bytes(out)
    if len(out) != len(src) or any(out[a:b] != src[a:b] for a, b in keep):
        raise AssertionError('refit изменил закреплённые байты')
    if decompress(out, len(data)) != data:
        raise AssertionError('refit собрал поток, который распаковывается не в те данные')
    return out
