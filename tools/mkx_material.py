import struct
from dataclasses import dataclass

from mkx_package import IMPORT_COUNT_OFF

COLOR = struct.Struct('<4f')


def _name(pkg, pos):
    return pkg.names[struct.unpack_from('<i', pkg.data, pos)[0]]


@dataclass
class Span:
    name: str
    typ: str
    start: int  # first byte of the tag
    value: int  # first byte of the value
    size: int
    end: int


def _tag_list(pkg, pos):
    """Spans of a tagged property list and the position just past its None terminator."""
    spans = []
    while True:
        name = _name(pkg, pos)
        if name == 'None':
            return spans, pos + 8
        typ = _name(pkg, pos + 8)
        size = struct.unpack_from('<i', pkg.data, pos + 16)[0]
        value = pos + 24 + (8 if typ == 'StructProperty' else 0)  # struct type name
        if typ == 'BoolProperty':
            size = 4
        spans.append(Span(name, typ, pos, value, size, value + size))
        pos = value + size


def _tags(pkg, pos):
    """Yield (name, type, value_pos, size) for a tagged property list."""
    for s in _tag_list(pkg, pos)[0]:
        yield s.name, s.typ, s.value, s.size


def _param_slots(pkg, mic_name, prop):
    """parameter name -> position of its ParameterValue, for one parameter array of a MIC."""
    exp = pkg.export(mic_name)
    for name, typ, pos, size in _tags(pkg, exp.offset):
        if name != prop:
            continue
        count = struct.unpack_from('<i', pkg.data, pos)[0]
        q = pos + 4
        slots = {}
        for _ in range(count):
            param, value_pos = None, None
            for ename, etyp, epos, esize in _tags(pkg, q):
                if ename == 'ParameterName':
                    param = _name(pkg, epos)
                elif ename == 'ParameterValue':
                    value_pos = epos
                q = epos + esize
            q += 8  # trailing None of the element
            slots[param] = value_pos
        return slots
    raise KeyError(f'{mic_name} has no {prop}')


def _vector_slots(pkg, mic_name):
    return _param_slots(pkg, mic_name, 'VectorParameterValues')


def vector_params(pkg, mic_name):
    return {k: COLOR.unpack_from(pkg.data, pos) for k, pos in _vector_slots(pkg, mic_name).items()}


def set_vector_param(pkg, mic_name, param, rgba):
    slots = _vector_slots(pkg, mic_name)
    if param not in slots:
        raise KeyError(f'{mic_name}: no vector parameter {param}')
    COLOR.pack_into(pkg.data, slots[param], *rgba)


def scalar_params(pkg, mic_name):
    return {k: struct.unpack_from('<f', pkg.data, pos)[0]
            for k, pos in _param_slots(pkg, mic_name, 'ScalarParameterValues').items()}


def set_scalar_param(pkg, mic_name, param, value):
    slots = _param_slots(pkg, mic_name, 'ScalarParameterValues')
    if param not in slots:
        raise KeyError(f'{mic_name}: no scalar parameter {param}')
    struct.pack_into('<f', pkg.data, slots[param], value)


def object_ref(pkg, name):
    """The value a property stores to point at an export: its 1-based index in the export table."""
    found = [i + 1 for i, e in enumerate(pkg.exports) if e.name == name]
    if len(found) != 1:
        raise KeyError(f'{name}: found {len(found)} exports')
    return found[0]


def _ref_slots(pkg, obj, prop):
    exp = pkg.export(obj)
    for name, typ, pos, size in _tags(pkg, exp.offset):
        if name != prop:
            continue
        if typ == 'ObjectProperty' and size == 4:
            return [pos]
        if typ == 'ArrayProperty':
            n = struct.unpack_from('<i', pkg.data, pos)[0]
            if size == 4 + 4 * n:
                return [pos + 4 + 4 * i for i in range(n)]
        raise KeyError(f'{obj}.{prop} is not an object reference')
    raise KeyError(f'{obj} has no property {prop}')


def get_object_refs(pkg, obj, prop):
    return [struct.unpack_from('<i', pkg.data, slot)[0] for slot in _ref_slots(pkg, obj, prop)]


def set_object_ref(pkg, obj, prop, target, index=0):
    """Point obj.prop (or element index of an object array) at another export of the package."""
    slots = _ref_slots(pkg, obj, prop)
    if not 0 <= index < len(slots):
        raise IndexError(f'{obj}.{prop} has {len(slots)} entries, no [{index}]')
    struct.pack_into('<i', pkg.data, slots[index], object_ref(pkg, target))


def import_ref(pkg, path):
    """The value a property stores to point at an import: minus its 1-based index in the import table.

    path is the full dotted path, outermost first: MaterialLibraries.CHAR_MaterialLibrary.Textures.CHAR_Grey.
    The outer packages may be exports (CHAR_Tremor_A exports a Package MaterialLibraries).
    """
    count = struct.unpack_from('<I', pkg.data, IMPORT_COUNT_OFF)[0]
    found = [-i for i in range(1, count + 1) if pkg.object_path(-i) == path]
    if len(found) != 1:
        raise KeyError(f'{path}: found {len(found)} imports')
    return found[0]


def retarget_texture(pkg, old, new):
    """Point every material that uses texture old at texture new, in place (refs as object_ref / import_ref give).

    A compiled Material binds its samplers from the FMaterialUniformExpressionTexture entries in its tail (sampler
    PixelTexture2D_N is the N-th of them), so a texture the shader adds without any tint is recoloured only by
    swapping it. ReferencedTextures of materials and instances follow. Returns (tail entries, ReferencedTextures
    entries) changed.
    """
    key = struct.pack('<iii', pkg.names.index('FMaterialUniformExpressionTexture'), 0, old)
    tails = refs = 0
    for exp in pkg.exports:
        if exp.class_name not in ('Material', 'MaterialInstanceConstant', 'MaterialInstanceTimeVarying'):
            continue
        spans, tags_end = _tag_list(pkg, exp.offset)
        for s in spans:
            if s.name != 'ReferencedTextures':
                continue
            n = struct.unpack_from('<i', pkg.data, s.value)[0]
            if s.size != 4 + 4 * n:
                raise ValueError(f'{exp.name}.ReferencedTextures is not an object array')
            for pos in range(s.value + 4, s.end, 4):
                if struct.unpack_from('<i', pkg.data, pos)[0] == old:
                    struct.pack_into('<i', pkg.data, pos, new)
                    refs += 1
        end = exp.offset + exp.size
        at = pkg.data.find(key, tags_end, end) if exp.class_name == 'Material' else -1
        while at >= 0:
            struct.pack_into('<i', pkg.data, at + 8, new)
            tails += 1
            at = pkg.data.find(key, at + len(key), end)
    return tails, refs


def _vector_elements(pkg, mic):
    """name -> ((whole element, value offset), (element without its ExpressionGUID, value offset))."""
    for s in _tag_list(pkg, pkg.export(mic).offset)[0]:
        if s.name != 'VectorParameterValues':
            continue
        q, out = s.value + 4, {}
        for _ in range(struct.unpack_from('<i', pkg.data, s.value)[0]):
            spans, end = _tag_list(pkg, q)
            by = {e.name: e for e in spans}
            whole = bytes(pkg.data[q:end])
            guid, value = by['ExpressionGUID'], by['ParameterValue'].value
            slim = whole[:guid.start - q] + whole[guid.end - q:]
            slim_value = value - (guid.end - guid.start if guid.start < value else 0)
            out[_name(pkg, by['ParameterName'].value)] = ((whole, value - q), (slim, slim_value - q))
            q = end
        return s, out
    raise KeyError(f'{mic} has no vector parameters')


def own_vector_params(pkg, mic, values, template):
    """Give a MIC vector parameters of its own in place of its texture and scalar ones, at the same export size.

    The export cannot grow, so its tags are rebuilt: elements are copied from template (an instance of the same
    base material, so the expression GUIDs match), elements that don't fit whole drop their GUID from the end
    (the engine finds parameters by name), and ReferencedTextures, taken from the template, absorbs the slack
    with repeated entries. Textures then come from the parent chain.
    """
    exp = pkg.export(mic)
    spans, tags_end = _tag_list(pkg, exp.offset)
    vec_tag, elements = _vector_elements(pkg, template)
    missing = [k for k in values if k not in elements]
    if missing:
        raise KeyError(f'{template} has no vector parameters {missing}')
    ref_tag = next(s for s in _tag_list(pkg, pkg.export(template).offset)[0] if s.name == 'ReferencedTextures')
    refs = get_object_refs(pkg, template, 'ReferencedTextures')
    dropped = ('TextureParameterValues', 'ScalarParameterValues', 'VectorParameterValues', 'ReferencedTextures')
    kept = b''.join(bytes(pkg.data[s.start:s.end]) for s in spans if s.name not in dropped)
    terminator = bytes(pkg.data[tags_end - 8:tags_end])
    tail = bytes(pkg.data[tags_end:exp.offset + exp.size])
    header = vec_tag.value - vec_tag.start
    budget = exp.size - len(kept) - len(terminator) - len(tail) - (header + 4) - (ref_tag.value - ref_tag.start + 4 + 4 * len(refs))

    names = list(values)
    for slim_count in range(len(names) + 1):
        forms = [elements[k][0 if i < len(names) - slim_count else 1] for i, k in enumerate(names)]
        slack = budget - sum(len(f[0]) for f in forms)
        if slack >= 0 and slack % 4 == 0 and (slack == 0 or refs):
            break
    else:
        raise ValueError(f'{mic}: {len(names)} vector parameters do not fit in {exp.size} bytes')
    parts = []
    for (raw, value_at), k in zip(forms, names):
        part = bytearray(raw)
        COLOR.pack_into(part, value_at, *values[k])
        parts.append(part)
    refs = refs + [refs[i % len(refs)] for i in range(slack // 4)]

    block = (_array_tag(pkg, vec_tag, [bytes(x) for x in parts]) + kept
             + _array_tag(pkg, ref_tag, [struct.pack('<i', r) for r in refs]) + terminator + tail)
    assert len(block) == exp.size
    pkg.data[exp.offset:exp.offset + exp.size] = block


def _array_tag(pkg, tag, items):
    """The bytes of array tag with its elements replaced by items."""
    head = bytearray(pkg.data[tag.start:tag.value])
    body = b''.join(items)
    struct.pack_into('<i', head, 16, 4 + len(body))
    return bytes(head) + struct.pack('<i', len(items)) + body


def _param_elements(pkg, tag):
    """(parameter name, raw bytes) of each element of a parameter array tag."""
    q, out = tag.value + 4, []
    for _ in range(struct.unpack_from('<i', pkg.data, tag.value)[0]):
        spans, end = _tag_list(pkg, q)
        out.append((_name(pkg, next(s.value for s in spans if s.name == 'ParameterName')), bytes(pkg.data[q:end])))
        q = end
    return out


def add_vector_params(pkg, mic, values, template, drop_scalars):
    """Add vector parameters a MIC lacks, keeping its other parameters, at the same export size.

    Elements come from template (an instance of the same base material, so the expression GUIDs match). A MIC
    with no vector parameters at all gets the array where the template keeps it. The room comes from the scalar
    overrides in drop_scalars: the caller must know they equal the parent's defaults, so dropping them changes
    nothing. When it is short, elements give up their ExpressionGUID from the end, as in own_vector_params.
    ReferencedTextures absorbs the slack with repeated entries.
    """
    exp = pkg.export(mic)
    spans, tags_end = _tag_list(pkg, exp.offset)
    by = {s.name: s for s in spans}
    if 'ScalarParameterValues' not in by:
        raise KeyError(f'{mic} has no scalar parameters to make room from')
    vectors = _param_elements(pkg, by['VectorParameterValues']) if 'VectorParameterValues' in by else []
    present = [k for k in values if k in dict(vectors)]
    if present:
        raise KeyError(f'{mic} already has {present}: set_vector_param changes them in place')
    vec_tag, elements = _vector_elements(pkg, template)
    missing = [k for k in values if k not in elements]
    if missing:
        raise KeyError(f'{template} has no vector parameters {missing}')
    scalars = _param_elements(pkg, by['ScalarParameterValues'])
    unknown = [k for k in drop_scalars if k not in dict(scalars)]
    if unknown:
        raise KeyError(f'{mic} has no scalar parameters {unknown}')
    if 'VectorParameterValues' not in by:
        order = [s.name for s in _tag_list(pkg, pkg.export(template).offset)[0]]
        after = order[order.index('VectorParameterValues') + 1:]
        at = next((i for i, s in enumerate(spans) if s.name in after), len(spans))
        spans = spans[:at] + [vec_tag] + spans[at:]

    arrays = {'ScalarParameterValues': [raw for k, raw in scalars if k not in drop_scalars]}
    refs = get_object_refs(pkg, mic, 'ReferencedTextures')
    tail = bytes(pkg.data[tags_end - 8:exp.offset + exp.size])  # None terminator and what follows the tags

    def assemble(added, refs):
        arrays['VectorParameterValues'] = [raw for _, raw in vectors] + added
        arrays['ReferencedTextures'] = [struct.pack('<i', r) for r in refs]
        return b''.join(_array_tag(pkg, s, arrays[s.name]) if s.name in arrays else bytes(pkg.data[s.start:s.end])
                        for s in spans) + tail

    names = list(values)
    for slim_count in range(len(names) + 1):
        added = []
        for i, k in enumerate(names):
            raw, value_at = elements[k][0 if i < len(names) - slim_count else 1]
            part = bytearray(raw)
            COLOR.pack_into(part, value_at, *values[k])
            added.append(bytes(part))
        slack = exp.size - len(assemble(added, refs))
        if slack >= 0 and slack % 4 == 0 and (slack == 0 or refs):
            break
    else:
        raise ValueError(f'{mic}: dropping {drop_scalars} leaves no room for {names}')
    block = assemble(added, refs + [refs[i % len(refs)] for i in range(slack // 4)])
    assert len(block) == exp.size
    pkg.data[exp.offset:exp.offset + exp.size] = block


@dataclass
class NewParam:
    """A parameter for add_params: the forms its element can take, best first, and the value to write."""
    tag: Span     # the template's parameter array, used when the MIC has no such array yet
    value: bytes  # packed ParameterValue
    forms: list   # [(element bytes, value offset)]: the whole element, then without its ExpressionGUID


def _element_forms(pkg, tag):
    q, out = tag.value + 4, {}
    for _ in range(struct.unpack_from('<i', pkg.data, tag.value)[0]):
        spans, end = _tag_list(pkg, q)
        by = {e.name: e for e in spans}
        whole, value = bytes(pkg.data[q:end]), by['ParameterValue'].value
        forms = [(whole, value - q)]
        if 'ExpressionGUID' in by:
            guid = by['ExpressionGUID']
            cut = guid.end - guid.start if guid.start < value else 0
            forms.append((whole[:guid.start - q] + whole[guid.end - q:], value - q - cut))
        out[_name(pkg, by['ParameterName'].value)] = forms
        q = end
    return out


def template_param(pkg, templates, prop, name, value):
    """NewParam for name, copied from the first template that has it (same base material, so the GUID matches)."""
    for t in templates:
        span = next((s for s in _tag_list(pkg, pkg.export(t).offset)[0] if s.name == prop), None)
        forms = _element_forms(pkg, span) if span else {}
        if name in forms:
            packed = COLOR.pack(*value) if prop == 'VectorParameterValues' else struct.pack('<f', value)
            return NewParam(span, packed, forms[name])
    raise KeyError(f'none of {templates} has {prop} {name}')


def renamed_param(pkg, param, name):
    """The same parameter under another name, without ExpressionGUID (that GUID belongs to the original).

    For a parameter no instance in the package overrides: the base material knows it, but there is no element to
    copy. The name must already be in the package's name table, which cannot grow.
    """
    raw, value_at = param.forms[-1]
    if struct.unpack_from('<i', raw, 0)[0] != pkg.names.index('ParameterName'):
        raise ValueError('the element does not start with ParameterName')
    part = bytearray(raw)
    struct.pack_into('<ii', part, 24, pkg.names.index(name), 0)
    return NewParam(param.tag, param.value, [(bytes(part), value_at)])


def add_params(pkg, mic, params, drop_scalars):
    """Add the scalar and vector parameters a MIC lacks, keeping the rest, at the same export size.

    params maps a parameter name to its NewParam. Room comes from the scalar overrides in drop_scalars (the caller
    must know they equal the base material's defaults) and from repeated ReferencedTextures entries. When it is
    short, the new elements give up their ExpressionGUID from the end: the engine finds parameters by name. The
    slack is filled with repeated ReferencedTextures entries.
    """
    exp = pkg.export(mic)
    spans, tags_end = _tag_list(pkg, exp.offset)
    have = {s.name: _param_elements(pkg, s) for s in spans if s.name in ('ScalarParameterValues', 'VectorParameterValues')}
    clash = [k for k, p in params.items() if k in dict(have.get(p.tag.name, []))]
    if clash:
        raise KeyError(f'{mic} already has {clash}: set_vector_param / set_scalar_param change them in place')
    unknown = [k for k in drop_scalars if k not in dict(have.get('ScalarParameterValues', []))]
    if unknown:
        raise KeyError(f'{mic} has no scalar parameters {unknown}')
    for p in params.values():
        if p.tag.name not in [s.name for s in spans]:
            at = next((i for i, s in enumerate(spans) if s.name not in (
                'ScalarParameterValues', 'TextureParameterValues', 'VectorParameterValues')), len(spans))
            spans = spans[:at] + [p.tag] + spans[at:]
    refs = list(dict.fromkeys(get_object_refs(pkg, mic, 'ReferencedTextures')))
    tail = bytes(pkg.data[tags_end - 8:exp.offset + exp.size])  # None terminator and what follows the tags

    def assemble(choice, refs):
        arrays = {prop: [raw for k, raw in elements if k not in drop_scalars or prop != 'ScalarParameterValues']
                  for prop, elements in have.items()}
        for p, (raw, value_at) in zip(params.values(), choice):
            part = bytearray(raw)
            part[value_at:value_at + len(p.value)] = p.value
            arrays.setdefault(p.tag.name, []).append(bytes(part))
        arrays['ReferencedTextures'] = [struct.pack('<i', r) for r in refs]
        return b''.join(_array_tag(pkg, s, arrays[s.name]) if s.name in arrays else bytes(pkg.data[s.start:s.end])
                        for s in spans) + tail

    items = list(params.values())
    for slim in range(len(items) + 1):
        choice = [p.forms[min(len(p.forms) - 1, int(i >= len(items) - slim))] for i, p in enumerate(items)]
        slack = exp.size - len(assemble(choice, refs))
        if slack >= 0 and slack % 4 == 0 and (slack == 0 or refs):
            break
    else:
        raise ValueError(f'{mic}: dropping {drop_scalars} leaves no room for {list(params)}')
    block = assemble(choice, refs + [refs[i % len(refs)] for i in range(slack // 4)])
    assert len(block) == exp.size
    pkg.data[exp.offset:exp.offset + exp.size] = block


@dataclass
class UniformExpression:
    offset: int     # в pkg.data, начало записи (FName класса)
    kind: str       # FMaterialUniformExpression без приставки: VectorParameter, Constant, Time, ...
    param: str      # имя параметра у *Parameter, иначе ''
    value: tuple    # значение по умолчанию у параметров и константы; у Texture — (ссылка на объект, ...)


def uniform_expressions(pkg, exp):
    """Выражения из хвоста скомпилированного материала (за тегами) по порядку записи.

    Из них шейдер получает константы: векторы в cb0 подряд с какого-то регистра, за ними скаляры по четыре в
    регистр. Вложенные выражения (Time и Constant внутри FoldedMath, Periodic, AppendVector) своих регистров не
    занимают, так что номер регистра надо сверять с кодом шейдера (docs/effect-search.md). Записи ищутся по FName
    класса с номером 0: это разбор по образцу, а не полный формат.
    """
    data = pkg.data
    kinds = {i: n[len('FMaterialUniformExpression'):] for i, n in enumerate(pkg.names)
             if n.startswith('FMaterialUniformExpression')}
    start, end = _tag_list(pkg, exp.offset)[1], exp.offset + exp.size
    out, p = [], start
    while p < end - 8:
        index, number = struct.unpack_from('<ii', data, p)
        kind = kinds.get(index) if number == 0 else None
        if kind is None:
            p += 1
            continue
        param, value = '', ()
        if kind in ('VectorParameter', 'ScalarParameter', 'TextureParameter'):
            name = struct.unpack_from('<i', data, p + 8)[0]
            param = pkg.names[name] if 0 <= name < len(pkg.names) else '?'
            if kind == 'VectorParameter':
                value = COLOR.unpack_from(data, p + 16)
            elif kind == 'ScalarParameter':
                value = struct.unpack_from('<f', data, p + 16)
        elif kind == 'Constant':
            value = COLOR.unpack_from(data, p + 8)
        elif kind in ('Texture', 'FlipBookTextureParameter'):
            value = struct.unpack_from('<ii', data, p + 8)
        out.append(UniformExpression(p, kind, param, value))
        p += 8
    return out
