import numpy as np
import pytest

import raiden_kit  # noqa: F401  (кладёт research/raiden-gear в путь импорта)
import raiden_art as art

GREY, BLUE = (200, 196, 190), (40, 52, 96)      # блик на коже, белок глаза, белое кимоно; обмотки и ворот


def frame(color, kind):
    return np.array([[[*color, 255, kind]]], 'f4')


def painted(color, kind, palette='crimson', zone=art.CLOTH):
    return art.paint(frame(color, kind), palette, np.array([[zone]]))[0, 0]


@pytest.mark.parametrize('palette', ['crimson', 'violet'])
def test_only_the_kimono_takes_the_cloth_colour(palette):
    """Блик на коже и белок глаза такие же светлые и серые, как кимоно: красными они быть не должны."""
    assert tuple(painted(GREY, art.OTHER, palette)) == (*GREY, 255)
    assert tuple(painted(GREY, art.BAND, palette)) == (*GREY, 255)
    cloth = painted(GREY, art.KIMONO, palette)[:3]
    assert np.allclose(cloth / cloth.max(), np.array(art.PAINT[palette][0]) / max(art.PAINT[palette][0]), atol=.02)


def test_band_colour_stays_off_what_is_not_cloth():
    assert tuple(painted(BLUE, art.OTHER)) == (*BLUE, 255)
    for kind in (art.BAND, art.KIMONO):
        assert tuple(painted(BLUE, kind)[:3]) != BLUE


def test_items_are_painted_by_their_zone_whatever_they_are_made_of():
    assert tuple(painted(BLUE, art.OTHER, zone=art.PADS)[:3]) != BLUE
    assert tuple(painted(BLUE, art.OTHER, zone=art.AS_IS)) == (*BLUE, 255)


def test_default_palette_is_the_frame_without_its_material():
    assert art.paint(frame(GREY, art.KIMONO), 'default', np.array([[art.CLOTH]])).tolist() == [[[*GREY, 255]]]


def test_materials_of_the_costume():
    assert [art.material(n) for n in ('RA_B1_Cloth1_MIC', 'RA_B1_Cloth2_MIC', 'RA_B1_Cloth3_MIC', 'RA_B1_Skin_MIC',
                                      'RA_B_EyesMouth_MIC', 'RA_B1_Leather_MIC', '')] == \
        [art.KIMONO, art.BAND, art.BAND, art.OTHER, art.OTHER, art.OTHER, art.OTHER]
