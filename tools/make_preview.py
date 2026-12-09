"""Превью скина из скриншота игры: боец на тренировочной арене, вертикальный кадр 3:4.

В зеркальном бою (Тремор против Тремора) второй боец носит окраску Option, поэтому один скриншот даёт оба превью:
левый боец — preview.jpg, правый — preview_option.jpg.

    .venv/bin/python tools/make_preview.py кадр.png heroes/<герой>/skins/previews/<id> --main x0,y0,x1,y1 --option x0,y0,x1,y1
"""
import argparse
import os

from PIL import Image

SIZE = (768, 1024)


def fit_box(box, frame_size, aspect=SIZE[0] / SIZE[1]):
    """Рамка вокруг бойца, расширенная до 3:4 от её центра и сдвинутая внутрь кадра."""
    x0, y0, x1, y1 = box
    fw, fh = frame_size
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    if h > fh:
        h, w = fh, fh * aspect
    if w > fw:
        w, h = fw, fw / aspect
    w, h = round(w), round(h)
    nx0 = min(max(round((x0 + x1 - w) / 2), 0), fw - w)
    ny0 = min(max(round((y0 + y1 - h) / 2), 0), fh - h)
    return nx0, ny0, nx0 + w, ny0 + h


def make(frame_path, out_dir, main_box, option_box=None):
    frame = Image.open(frame_path).convert('RGB')
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name, box in (('preview.jpg', main_box), ('preview_option.jpg', option_box)):
        if box is None:
            continue
        img = frame.crop(fit_box(box, frame.size)).resize(SIZE, Image.LANCZOS)
        img.save(os.path.join(out_dir, name), 'JPEG', quality=90)
        written.append(name)
    return written


def _box(text):
    return tuple(int(v) for v in text.split(','))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('frame')
    ap.add_argument('out_dir')
    ap.add_argument('--main', type=_box, required=True, help='рамка левого бойца в пикселях кадра')
    ap.add_argument('--option', type=_box, help='рамка правого бойца (окраска Option)')
    args = ap.parse_args()
    for name in make(args.frame, args.out_dir, args.main, args.option):
        print(os.path.join(args.out_dir, name))
