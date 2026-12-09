"""Particle colors: ParticleSystem -> Emitters -> LODLevels -> Modules -> FRawDistributionVector.

Cooked packages drop the distribution objects, so the game reads only the baked LookupTable:
two floats with the output range (min, max), then RGB triples (one per curve sample, or min/max
pairs for uniform distributions). Editing those floats in place recolors the effect.
"""
import colorsys
import struct
from dataclasses import dataclass

from mkx_material import _name, _tags


@dataclass
class ColorTable:
    module: str
    module_class: str
    prop: str
    offset: int  # first float of the LookupTable, i.e. the range header
    count: int   # floats including the 2-float header


def _props(pkg, exp):
    return {name: (typ, pos, size) for name, typ, pos, size in _tags(pkg, exp.offset)}


def _objects(pkg, exp, prop):
    entry = _props(pkg, exp).get(prop)
    if not entry:
        return []
    _, pos, _ = entry
    n = struct.unpack_from('<i', pkg.data, pos)[0]
    idx = struct.unpack_from(f'<{n}i', pkg.data, pos + 4)
    return [pkg.exports[i - 1] for i in idx if i > 0]


def _vector_tables(pkg, pos, prop=''):
    for name, typ, vpos, size in _tags(pkg, pos):
        if typ == 'ArrayProperty' and name == 'LookupTable':
            yield prop, vpos + 4, struct.unpack_from('<i', pkg.data, vpos)[0]
        elif typ == 'StructProperty' and _name(pkg, vpos - 8).startswith('FRawDistributionVector'):
            yield from _vector_tables(pkg, vpos, name)


def color_tables(pkg, system, lights=False, start=0):
    """Color tables of the system. lights adds ParticleModuleFXLight.LightColor (the light the effect casts);
    tables before start are skipped."""
    found = [e for e in pkg.exports if e.name == system and e.class_name == 'ParticleSystem']
    if len(found) != 1:
        raise KeyError(f'{system}: found {len(found)} particle systems')
    tables = {}
    for emitter in _objects(pkg, found[0], 'Emitters'):
        for lod in _objects(pkg, emitter, 'LODLevels'):
            for module in _objects(pkg, lod, 'Modules'):
                light = lights and module.class_name == 'ParticleModuleFXLight'
                if 'Color' not in module.class_name and not light:
                    continue
                for prop, offset, count in _vector_tables(pkg, module.offset):
                    if offset < start or (light and prop != 'LightColor'):
                        continue
                    if count >= 5 and (count - 2) % 3 == 0:
                        tables[offset] = ColorTable(module.name, module.class_name, prop, offset, count)
    return list(tables.values())


def retint(rgb, hue_range, min_sat, tint, floor):
    """Move a color whose hue is in hue_range to the tint hue, keeping its peak brightness.

    floor keeps that share of the darkest channel, so pastel HDR glows turn saturated instead of pink.
    Returns None for colors outside the range, so greys and already-warm colors stay as they are.
    """
    peak = max(rgb)
    if peak <= 1e-6:
        return None
    h, s, _ = colorsys.rgb_to_hsv(*(c / peak for c in rgb))
    if s < min_sat or not hue_range[0] <= h * 360 <= hue_range[1]:
        return None
    base = min(rgb) * floor
    top = max(tint)
    return tuple(base + (peak - base) * t / top for t in tint)


def recolor_system(pkg, system, fn, lights=False, start=0, skip=None):
    """Apply fn(rgb) -> rgb | None to every color sample of the system; returns how many changed.

    skip(table) -> True оставляет таблицу как есть (например, с замороженными байтами, mkx_hvs.is_frozen).
    """
    changed = 0
    for t in color_tables(pkg, system, lights, start):
        if skip is not None and skip(t):
            continue
        vals = list(struct.unpack_from(f'<{t.count}f', pkg.data, t.offset))
        hit = False
        for i in range(2, t.count, 3):
            new = fn(tuple(vals[i:i + 3]))
            if new is not None:
                vals[i:i + 3] = new
                changed += 1
                hit = True
        if hit:
            samples = vals[2:]
            vals[0] = min(vals[0], min(samples))
            vals[1] = max(samples)
            struct.pack_into(f'<{t.count}f', pkg.data, t.offset, *vals)
    return changed
