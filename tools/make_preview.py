"""Превью скина из скриншота игры: тренировочная арена, зеркальный бой (Рейден против Рейдена) — второй боец сам носит
окраску Option.

Обычный вид — оба бойца одним кадром, preview_both.jpg: слева основная окраска, справа Option.

    .venv/bin/python tools/make_preview.py кадр.png heroes/<герой>/skins/previews/<id> --both x0,y0,x1,y1

Прежний вид — два вертикальных кадра 3:4, preview.jpg и preview_option.jpg (--main и --option). Окно показывает его,
если preview_both.jpg нет.
"""
import argparse
import os

from PIL import Image

SIZE = (768, 1024)
SIZE_BOTH = (1536, 1000)    # пропорция места под картинку в окне: 479 × 312 (win/ui.cpp, kSlotW, kSlotH)
NAMES = ('preview_both.jpg', 'preview.jpg', 'preview_option.jpg')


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


def make_both(frame_path, out_dir, box):
    """box — рамка вокруг обоих бойцов. Миниатюра в списке — левая половина картинки, поэтому рамка нужна
    симметричная: основная окраска целиком слева."""
    frame = Image.open(frame_path).convert('RGB')
    os.makedirs(out_dir, exist_ok=True)
    img = frame.crop(fit_box(box, frame.size, SIZE_BOTH[0] / SIZE_BOTH[1])).resize(SIZE_BOTH, Image.LANCZOS)
    img.save(os.path.join(out_dir, NAMES[0]), 'JPEG', quality=90)
    return [NAMES[0]]


def _box(text):
    return tuple(int(v) for v in text.split(','))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('frame')
    ap.add_argument('out_dir')
    ap.add_argument('--both', type=_box, help='рамка обоих бойцов в пикселях кадра')
    ap.add_argument('--main', type=_box, help='рамка левого бойца')
    ap.add_argument('--option', type=_box, help='рамка правого бойца (окраска Option)')
    args = ap.parse_args()
    if bool(args.both) == bool(args.main or args.option):
        ap.error('нужна либо --both, либо --main и --option')
    made = make_both(args.frame, args.out_dir, args.both) if args.both else make(args.frame, args.out_dir, args.main, args.option)
    for name in made:
        print(os.path.join(args.out_dir, name))
