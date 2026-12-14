import pytest

import raiden_kit as k
import gear_tests


def test_items_go_on_in_the_order_checked_in_the_game():
    assert tuple(i.id for i in k.ITEMS) == tuple(gear_tests.SET)


@pytest.mark.parametrize('palette', [p.id for p in k.PALETTES if p.id != 'default'])
def test_palette_paints_only_the_items_that_are_on(palette):
    full = k.skin_for(palette, tuple(i.id for i in k.ITEMS))
    assert full == next(i.skin for i in k.s1.items() if i.palette == f'raiden-{palette}')
    bare = k.skin_for(palette, ())
    assert (bare.pads_paint, bare.option_pads, bare.option_belt) == (None, None, None)
    assert k.skin_for(palette, ('pads',)).pads_paint == full.pads_paint
    assert k.skin_for(palette, ('belt',)).option_belt == full.option_belt


def test_default_colours_without_trimmed_items_are_not_repainted(tmp_path):
    assert k.paint_costume('gear.xxx', str(tmp_path / 'paint' / 'out.xxx'), 'default', ('belt', 'ofuda')) == 'gear.xxx'
