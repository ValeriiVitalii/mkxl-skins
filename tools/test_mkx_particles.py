import os
import struct

import pytest

import mkx_particles
from mkx_package import Package

HERE = os.path.dirname(__file__)
SCRIPT_ASSETS = os.path.join(HERE, 'backup', 'Char_Tremor_A_ScriptAssets.xxx')
BURST = 'TR_RockProjectile_Crystal_Burst_FX'


@pytest.fixture(scope='module')
def pkg():
    return Package.load(SCRIPT_ASSETS)


def floats(p, t):
    return struct.unpack_from(f'<{t.count}f', p.data, t.offset)


def test_color_tables_of_crystal_burst(pkg):
    tables = mkx_particles.color_tables(pkg, BURST)
    assert all('Color' in t.module_class for t in tables)
    assert len({t.offset for t in tables}) == len(tables)
    by_count = {t.count: t for t in tables}
    assert {5, 65} <= set(by_count)
    dust = [t for t in tables if t.count == 5 and floats(pkg, t)[2:] == pytest.approx((0.072, 0.221, 0.143), abs=1e-3)]
    assert dust


def test_unknown_system_raises(pkg):
    with pytest.raises(KeyError):
        mkx_particles.color_tables(pkg, 'NoSuch_FX')


def test_retint_maps_green_and_skips_grey():
    red = mkx_particles.retint((0.072, 0.221, 0.143), hue_range=(70, 230), min_sat=0.2, tint=(1.0, 0.0, 0.0), floor=0.0)
    assert red == pytest.approx((0.221, 0.0, 0.0))
    assert mkx_particles.retint((0.3, 0.3, 0.3), (70, 230), 0.2, (1, 0, 0), 0) is None
    assert mkx_particles.retint((2.0, 0.2, 0.1), (70, 230), 0.2, (1, 0, 0), 0) is None


def test_recolor_system_roundtrip(tmp_path):
    p = Package.load(SCRIPT_ASSETS)
    before = len(p.data)
    swap = lambda c: (c[1], c[0], c[2]) if c[1] > c[0] * 1.2 else None
    changed = mkx_particles.recolor_system(p, BURST, swap)
    assert changed >= 20
    assert len(p.data) == before
    out = tmp_path / 'fx.xxx'
    p.save(out, target_size=os.path.getsize(SCRIPT_ASSETS))
    q = Package.load(out)
    for t in mkx_particles.color_tables(q, BURST):
        vals = floats(q, t)
        trip = [vals[i:i + 3] for i in range(2, t.count, 3)]
        assert all(not (g > r * 1.2) for r, g, _ in trip)
        assert vals[0] <= min(min(c) for c in trip) + 1e-6
        assert vals[1] >= max(max(c) for c in trip) - 1e-6
