"""Белые талисманы офуда на шляпе Повелителя бурь (третья вариация; ключ ofuda3; решение пользователя 10.12.2026).

В третьей вариации игра надевает вторую шляпу, Raiden_A_Hat_Trait3_sk из Char_Raiden_B_ScriptAssets.xxx, на тот же
сокет Hat_Attach. Шляпа не опалена, поэтому и талисманы на ней белые: форма и знаки — gear_ofuda с несгоревшими
длинами, без угля и подпалин, на радиусе RADIUS. Деталь ложится в обе перемычки каркаса этой шляпы (188 вершин,
232 треугольника), как на основной.

Краска — в собственный атлас шляпы 512 (Diff, Norm, Pmsk). Острова перемычек там узкие (17 и 6 точек поперёк),
поэтому бумага развёрнута в два прямоугольника в свободном левом верхнем углу атласа: лица и изнанки.

Материал шляпы — Raiden_A_Hat_Trait3_MIC, родитель CHAR_MetalGlow_MIC: основной слой — металл (PRIMARY_Metallic 1),
запасной — нет (ALTERNATE_Metallic 0). Под бумагой Pmsk переводит её на запасной слой: это проба, в игре не
проверено (см. PAPER_PMSK).

Та же шляпа лежит копией в UI_PS_RAIDEN_SCRIPTASSETS.xxx: экран выбора бойца надевает её на превью третьей вариации,
и талисманы нужны и там (решение пользователя 10.12.2026). Геометрия, кости, развёртка и все уровни текстур у копии те
же байт в байт, отличаются только ссылки на имена и объекты своего пакета в заголовках объектов. Поэтому сборка одна,
пакет задаёт параметр orig: build(out, base, gl.UI_ORIG) даёт те же байты объектов, что и в бою, — это сверяет
ui_mismatches.

Запуск: ../../../../.venv/bin/python gear_ofuda3.py — собирает OUT и UI_OUT из оригиналов и рисует SHEET и UI_SHEET.
"""
import os

import numpy as np
from PIL import Image

import gear_hat as gh
import gear_lib as gl
import gear_ofuda as go
from mkx_package import Package

KEY = 'ofuda3'
ORIG = gl.SCRIPT_ORIG
HAT = 'Raiden_A_Hat_Trait3_sk'
DIFF, NORM, PMSK = 'Raiden_A_Hat_Trait3_Diff', 'Raiden_A_Hat_Trait3_Norm', 'Raiden_A_Hat_Trait3_Pmsk'
TEXTURES = (DIFF, NORM, PMSK)
ALLOWED = (HAT,) + TEXTURES
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.SCRIPT)
UI_OUT = os.path.join(gl.BUILD, 'items', KEY, gl.UI)
SHEET = os.path.join(gl.IMG, 'set1_trait3_ofuda_build.jpg')
UI_SHEET = os.path.join(gl.IMG, 'set1_trait3_ofuda_ui_build.jpg')

ATLAS = 512                       # Diff, Norm и Pmsk шляпы — все 512
# Поля этой шляпы на ~5 см шире основной и с опущенной кромкой (край на 118° — 31,4 см): на радиусе основной
# шляпы (24,5 см) верхние ~2,5 см полосок прятались бы за кромкой. 29 см — на 2,4 см внутрь от края, как у основной
RADIUS = 29.0                     # см
# Прямоугольники бумаги (u0, v0, u1, v1) в точках атласа 512: свободный левый верхний угол, до шляпы не ближе
# 8 точек; 10 точек на см поперёк, ~9 вдоль
FRONT_RECT = (8.0, 8.0, 236.0, 28.0)
BACK_RECT = (8.0, 40.0, 236.0, 60.0)
BLEED_PX = 4                      # точек атласа 512: разгон краски в пустое место (мелкие уровни не берут бежевый фон)
FLAT_NORMAL = (128, 128, 255)
# Pmsk под бумагой, канал -> значение. G — маска свечения рун (GLOW_Color): 0, чтобы бумага не светилась. A = 255 —
# проба из задания: запасной слой, у которого металла нет. B = 255 — тоже: у Тремора A = 255 металл матовым не сделал
# (в игре), а у костюма Рейдена слой, похоже, выбирает B (разведка наплечников); у этой шляпы R = B = A = 0 везде
PAPER_PMSK = {1: 0, 2: 255, 3: 255}


def islands():
    """Участки атласа под лица (ISLAND_FRONT) и изнанки (ISLAND_BACK) полосок."""
    out = [None, None]
    out[go.ISLAND_FRONT] = gh.RectIsland(FRONT_RECT, ATLAS)
    out[go.ISLAND_BACK] = gh.RectIsland(BACK_RECT, ATLAS)
    return out


def _shape_kw():
    return dict(isl=islands(), lengths=go.WHOLE_LENGTHS, short=None, radius=RADIUS)


def shape(orig):
    return go.shape(orig, **_shape_kw())


def apply(edit, orig):
    """Пишет белые талисманы в перемычки каркаса шляпы edit (orig — шляпа оригинала)."""
    return go.apply(edit, orig, KEY, **_shape_kw())


# --- коробка Bounds ---

def fit_bounds(edit):
    """Расширяет Bounds меша до всех его вершин, как она посчитана в оригинале: коробка по размаху, сфера —
    радиусом в полудиагональ. Полоски висят под полями до 9 см ниже низа коробки оригинала; у основной шляпы
    коробка не менялась (с задачи 5 талисманы там вне неё). Коробка только растёт. Возвращает (низ, верх)."""
    lo0, hi0 = gl.mesh_bounds(edit)
    P = edit.P.astype('f8')
    gl.set_bounds(edit, np.minimum(lo0, P.min(0)), np.maximum(hi0, P.max(0)))
    lo, hi = gl.mesh_bounds(edit)
    if (P < lo - 1e-4).any() or (P > hi + 1e-4).any():
        raise ValueError('вершины шляпы не легли в коробку Bounds')
    return lo, hi


# --- краска ---

def covered(orig):
    """Точки атласа 512 под треугольниками шляпы оригинала, кроме перемычек: их забирают талисманы."""
    rows = np.setdiff1d(np.arange(len(orig.tris)), np.concatenate(gh.frame(orig).bridges))
    return gl.texel_mask(orig.UV[:, :2], orig.tris[rows], ATLAS)


def paint_textures(pkg, orig, of):
    """Бумага и знаки в Diff, разгон в пустое место, плоская Norm и PAPER_PMSK под ними. Возвращает маску вещи."""
    tex = gl.read_textures(pkg, TEXTURES)
    diff = np.asarray(tex[DIFF]).astype('f8')
    rgb = diff[..., :3].copy()
    painted = go.paint(rgb, of, scorched=False)
    full = gl.bleed(rgb, painted, covered(orig), BLEED_PX)
    diff[..., :3] = rgb
    images = {DIFF: Image.fromarray(np.clip(np.round(diff), 0, 255).astype('u1'), 'RGBA')}
    norm = np.asarray(tex[NORM]).copy()
    norm[full, :3] = FLAT_NORMAL
    images[NORM] = Image.fromarray(norm, 'RGBA')
    pm = np.asarray(tex[PMSK]).copy()
    for ch, value in PAPER_PMSK.items():
        pm[full, ch] = value
    images[PMSK] = Image.fromarray(pm, 'RGBA')
    gl.write_textures(pkg, images)
    return full


def mask(orig):
    """Точки атласа 512 вещи (бумага и разгон) — как их пишет build."""
    isl = islands()
    painted = isl[go.ISLAND_FRONT].mask | isl[go.ISLAND_BACK].mask
    return gl.bleed(np.zeros((ATLAS, ATLAS, 1)), painted, covered(orig), BLEED_PX)


# --- сборка ---

def load(base, orig=ORIG):
    pkg = Package.load(base)
    return pkg, gl.Edit.load(pkg, HAT), gl.Edit.load(Package.load(orig), HAT)


def check(out, base, orig=ORIG):
    """Пакет out — допустимая правка base (оригинал — orig): размер, хеш запуска, таблицы, меш шляпы; меняться могли
    только шляпа и три её текстуры. Иначе AssertionError (out удаляется), в том числе по структуре меша."""
    try:
        changed = gl.assert_package_ok(out, base, allowed=ALLOWED, orig=orig, meshes=(HAT,))
        errs = gl.structure_errors(out, (HAT,))
        if errs:
            raise AssertionError('; '.join(errs))
    except AssertionError:
        os.remove(out)
        raise
    return changed


def build(out, base=ORIG, orig=ORIG):
    """Пакет base -> out того же размера с белыми талисманами на шляпе Повелителя бурь. orig — оригинал пакета:
    gl.SCRIPT_ORIG (бой) или gl.UI_ORIG (экран выбора); base — он сам или его сборка без этой вещи."""
    pkg, edit, hat0 = load(base, orig)
    of = apply(edit, hat0)
    edit.write()
    lo, hi = fit_bounds(edit)
    m = paint_textures(pkg, hat0, of)
    gl.save_package(pkg, out, orig)
    check(out, base, orig)
    gl.save_mask(KEY, m, os.path.dirname(os.path.abspath(out)))
    d = of.detail
    print(f'талисманы Повелителя бурь: вершин {len(d.pos)} из 188, треугольников {len(d.tris)} из 232; полоски '
          f'{go.WIDTH:g} × {", ".join(f"{x:g}" for x in go.WHOLE_LENGTHS)} см на радиусе {RADIUS:g} см; '
          f'Bounds z {lo[2]:.2f}…{hi[2]:.2f} см')
    print(f'краска: точек атласа {int(m.sum())} из {ATLAS * ATLAS}; сохранено {out}')
    return out


def ui_mismatches(script_built, ui_built, script_orig=ORIG, ui_orig=gl.UI_ORIG):
    """Чем вещь экрана выбора отличается от вещи в бою. Объекты ALLOWED собранных пакетов script_built и ui_built
    должны расходиться ровно в тех байтах, где расходятся оригиналы (ссылки на имена и объекты своего пакета), и там
    остаться как в оригинале ui_orig. -> список расхождений, пустой — на экране выбора та же вещь, что в бою."""
    pkgs = [Package.load(p) for p in (script_orig, ui_orig, script_built, ui_built)]
    errs = []
    for name in ALLOWED:
        so, uo, sb, ub = (np.frombuffer(p.data, 'u1', p.export(name).size, p.export(name).offset) for p in pkgs)
        if not len(so) == len(uo) == len(sb) == len(ub):
            errs.append(f'{name}: размеры объекта {len(so)}, {len(uo)}, {len(sb)}, {len(ub)}')
            continue
        own = so != uo
        if not np.array_equal(sb != ub, own):
            errs.append(f'{name}: сборки расходятся в {int(((sb != ub) != own).sum())} байтах не там, где оригиналы')
        if not np.array_equal(ub[own], uo[own]):
            errs.append(f'{name}: изменены свои байты пакета экрана выбора ({int((ub[own] != uo[own]).sum())})')
        if np.array_equal(ub, uo):
            errs.append(f'{name}: на экране выбора объект не изменён')
    return errs


# --- лист ---

def model(script, body=gl.ORIG):
    """Тело из пакета body, на голове — шляпа Повелителя бурь из пакета script со своей текстурой."""
    return gl.Model(body, hat=(script, HAT, DIFF))


BACK_RIGHT_CLOSE = dict(yaw=gh.BACK_RIGHT, center=(-16, 17, 199), scale=20.0)    # см, точек на см
VIEWS = [('как с камеры первого игрока', gh.P1_VIEW),
         ('сзади справа крупно', BACK_RIGHT_CLOSE),
         ('сзади справа', dict(yaw=gh.BACK_RIGHT)),
         ('сбоку (справа)', dict(yaw=-np.pi / 2)),
         ('сзади', dict(yaw=np.pi)),
         ('спереди', dict(yaw=0.0)),
         ('снизу, поля целиком (без тела ниже 190 см)', dict(yaw=0.0, pitch=-np.pi / 2, cut=190.0, scale=7.5)),
         ('сгиб и наклон головы, сзади справа', dict(yaw=gh.BACK_RIGHT, center=(-4, 4, 194), scale=8.0,
                                                     pose=gh.TILT_POSE))]
UI_VIEWS = [('сзади справа крупно', BACK_RIGHT_CLOSE), ('сзади справа', dict(yaw=gh.BACK_RIGHT))]
TITLE = f'Белые талисманы на шляпе Повелителя бурь (ofuda3): до / после, радиус {RADIUS:g} см; кадры отражены — как в игре'
UI_TITLE = 'Талисманы Повелителя бурь на экране выбора (копия шляпы в UI_PS_RAIDEN_SCRIPTASSETS): до / после'


def render_sheet(base, built, path=SHEET, body_before=gl.ORIG, body_after=gl.ORIG, views=VIEWS, title=TITLE):
    """Лист «до / после» по пакетам с шляпой base и built (Char_Raiden_B_ScriptAssets или UI_PS_RAIDEN_SCRIPTASSETS);
    тело — из body_before и body_after."""
    return gh.views_sheet(model(base, body_before), model(built, body_after), path, title, views, cols=4)


if __name__ == '__main__':
    built = build(OUT)
    ui = build(UI_OUT, gl.UI_ORIG, gl.UI_ORIG)
    errs = ui_mismatches(built, ui)
    if errs:
        raise SystemExit('экран выбора расходится с боем: ' + '; '.join(errs))
    print(f'лист: {render_sheet(ORIG, built)}')
    print(f'лист экрана выбора: {render_sheet(gl.UI_ORIG, ui, UI_SHEET, views=UI_VIEWS, title=UI_TITLE)}')
