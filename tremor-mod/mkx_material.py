import struct
from dataclasses import dataclass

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
