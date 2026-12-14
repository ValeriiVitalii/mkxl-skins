from PIL import Image

import make_preview


def test_narrow_box_is_widened_to_3_4_around_its_center():
    assert make_preview.fit_box((600, 200, 900, 1000), (1800, 1169)) == (450, 200, 1050, 1000)


def test_wide_box_is_made_taller_and_kept_inside_the_frame():
    x0, y0, x1, y1 = make_preview.fit_box((100, 500, 700, 800), (1800, 1169))
    assert (x0, x1) == (100, 700)
    assert y1 - y0 == 800 and y0 >= 0 and y1 <= 1169


def test_box_at_the_edge_is_shifted_inside():
    assert make_preview.fit_box((0, 100, 300, 900), (1800, 1169)) == (0, 100, 600, 900)


def test_box_taller_than_the_frame_is_cut_to_the_frame():
    x0, y0, x1, y1 = make_preview.fit_box((800, -50, 900, 1300), (1800, 1169))
    assert (y0, y1) == (0, 1169)
    assert x1 - x0 == round(1169 * 3 / 4)


def test_mirror_frame_gives_main_and_option_previews(tmp_path):
    frame = Image.new('RGB', (1800, 1169), 'black')
    frame.paste((200, 0, 0), (300, 200, 700, 1000))
    frame.paste((0, 0, 200), (1100, 200, 1500, 1000))
    src = tmp_path / 'mirror.png'
    frame.save(src)

    out = make_preview.make(str(src), str(tmp_path / 'tremor-x'), (300, 200, 700, 1000), (1100, 200, 1500, 1000))

    main = Image.open(tmp_path / 'tremor-x' / 'preview.jpg')
    option = Image.open(tmp_path / 'tremor-x' / 'preview_option.jpg')
    assert main.size == option.size == (768, 1024)
    assert main.getpixel((384, 512))[0] > 150
    assert option.getpixel((384, 512))[2] > 150
    assert sorted(out) == ['preview.jpg', 'preview_option.jpg']


def test_one_picture_of_both_fighters_fills_the_panel(tmp_path):
    frame = Image.new('RGB', (2000, 1084), 'black')
    frame.paste((200, 0, 0), (200, 80, 800, 1040))
    frame.paste((0, 0, 200), (1150, 80, 1750, 1040))
    src = tmp_path / 'mirror.png'
    frame.save(src)

    out = make_preview.make_both(str(src), str(tmp_path / 'raiden-x'), (200, 10, 1750, 1060))

    both = Image.open(tmp_path / 'raiden-x' / 'preview_both.jpg')
    assert out == ['preview_both.jpg'] and set(out) < set(make_preview.NAMES)
    assert both.size == make_preview.SIZE_BOTH
    w, h = both.size
    # Основная окраска целиком в левой половине: из неё окно режет миниатюру.
    assert both.getpixel((w // 4, h // 2))[0] > 150 and both.getpixel((3 * w // 4, h // 2))[2] > 150
    assert max(both.getpixel((w // 2, h // 2))) < 30
