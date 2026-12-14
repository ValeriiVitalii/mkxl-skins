"""Комплект костюма для переключателя: все сочетания предметов наборов и расцветок в одной папке (skin.json формата 2).

Переключатель ничего не собирает сам, он только ставит готовые файлы. Поэтому каждое сочетание предметов в каждой
расцветке собирается и проверяется здесь, а в папке хранятся отличия: общие сжатые блоки и раскладка каждого файла из
них и из блоков оригинала (skinpatch.Pool). Соседние сочетания отличаются немногими блоками, и склад во много раз
меньше, чем сумма патчей.

Правила состава, по решению пользователя 14.12.2026:
- расцветка принадлежит костюму, а не набору: новая расцветка собирается для всех наборов, новый набор — во всех
  расцветках. Kit.finish не выпускает комплект, в котором какого-то сочетания нет;
- все предметы можно снять: тогда остаётся одна расцветка (сборка без набора), а у родных цветов — сам костюм игры;
- предмет, который держится на другом (Item.needs), без него не собирается и не надевается.

Порядок работы героя: combinations() даёт сочетания, build_tree собирает геометрию, герой докрашивает пакеты, Kit.add
принимает и проверяет их, Kit.finish пишет папку.
"""
import concurrent.futures
import dataclasses
import hashlib
import itertools
import json
import os
import shutil
import struct

import mkx_hvs
import skinpatch
from mkx_package import EXPORT_COUNT_OFF, EXPORT_ENTRY, EXPORT_OFFSET_OFF, Package

FORMAT = 2
DATA = 'kit.bin'
DEFAULT = 'default'      # расцветка «как в игре»: без предметов это оригинал, такой сборки в комплекте нет


@dataclasses.dataclass(frozen=True)
class Item:
    id: str
    title: str
    note: str            # одна строка под названием рядом с бойцом
    needs: tuple = ()    # id предметов того же набора, без которых этот не держится


@dataclasses.dataclass(frozen=True)
class Set:
    id: str
    title: str
    items: tuple


@dataclasses.dataclass(frozen=True)
class Palette:
    id: str
    title: str
    colors: tuple        # три цвета плашки в окне, '#rrggbb'


def subsets(items):
    """Сочетания предметов, в которых у каждого есть всё, на чём он держится: кортежи id в порядке items, от пустого."""
    out = []
    for n in range(len(items) + 1):
        for some in itertools.combinations(items, n):
            ids = tuple(i.id for i in some)
            if all(need in ids for i in some for need in i.needs):
                out.append(ids)
    return out


def combinations(sets, palettes):
    """Все сборки комплекта: (набор, предметы, расцветка). Без предметов набор — ''."""
    out = [('', (), p.id) for p in palettes if p.id != DEFAULT]
    for s in sets:
        out += [(s.id, ids, p.id) for ids in subsets(s.items) if ids for p in palettes]
    return out


def workers(initializer=None, *args):
    """Процессы для сборки: вещь занимает около 1,5 ГБ памяти, поэтому их меньше, чем ядер."""
    return concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) - 2)),
                                                  initializer=initializer, initargs=args)


def build_tree(root, file, items, bases, step, executor):
    """Пакеты file со всеми сочетаниями items поверх каждой основы: {(основа, предметы): путь}.

    Предметы кладутся в порядке items, каждый — на готовый пакет без него, поэтому полный набор выходит байт в байт
    таким же, как при обычной сборке по очереди. bases — {ключ: путь}; step(предмет, dst, src, основа) — функция
    модуля: её вызывают процессы executor."""
    done = {(base, ()): path for base, path in bases.items()}
    for n in range(1, len(items) + 1):
        jobs = {}
        for base in bases:
            for ids in (i for i in subsets(items) if len(i) == n):
                dst = os.path.join(root, base, '+'.join(ids), file)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                jobs[executor.submit(step, ids[-1], dst, done[base, ids[:-1]], base)] = (base, ids), dst
        for job in concurrent.futures.as_completed(jobs):
            job.result()
            key, dst = jobs[job]
            done[key] = dst
    return done


def tables(path):
    """Сводка и таблицы имён, импортов и экспортов пакета: с другими игра не запускается (docs/skin-pitfalls.md)."""
    p = Package.load(path)
    count = struct.unpack_from('<I', p.data, EXPORT_COUNT_OFF)[0]
    offset = struct.unpack_from('<Q', p.data, EXPORT_OFFSET_OFF)[0]
    return bytes(p.data[:offset + count * EXPORT_ENTRY.size])


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


class Kit:
    def __init__(self, out_dir, meta, sets, palettes, backup):
        """meta — поля skin.json: id, title, hero_id, hero_title, costume, costume_title."""
        if not sets or not all(s.items for s in sets) or DEFAULT not in [p.id for p in palettes]:
            raise ValueError(f'комплекту нужны набор с предметами и расцветка {DEFAULT}: без них окну нечего показать')
        self.out_dir, self.meta, self.sets, self.palettes, self.backup = out_dir, meta, sets, palettes, backup
        self.pool = skinpatch.Pool()
        self.patches = bytearray()
        self.files = {}         # файл -> (оригинал, его таблицы, запись skin.json)
        self.builds = {}

    def _original(self, file):
        if file not in self.files:
            path = os.path.join(self.backup, file)
            orig = _read(path)
            self.files[file] = (orig, tables(path), {'size': len(orig), 'original_sha256': _sha(orig), 'results': []})
        return self.files[file]

    def _result(self, file, path):
        orig, orig_tables, entry = self._original(file)
        res = _read(path)
        sha = _sha(res)
        if sha == entry['original_sha256']:
            return None
        for n, known in enumerate(entry['results']):
            if known['sha256'] == sha:
                return n
        mkx_hvs.check(orig, res, file)
        if tables(path) != orig_tables:
            raise ValueError(f'{path}: изменены сводка или таблицы имён, импортов, экспортов — игра не запустится')
        patch = skinpatch.make_patch(orig, res, self.pool)
        if skinpatch.apply_patch(orig, patch, self.pool.data) != res:
            raise ValueError(f'{path}: патч не воспроизводит пакет')
        entry['results'].append({'sha256': sha, 'patch': [len(self.patches), len(patch)]})
        self.patches += patch
        return len(entry['results']) - 1

    def add(self, set_id, items, palette, packages):
        """packages — {имя файла игры: путь к собранному}. Файл, который вышел равным оригиналу, в сборку не идёт."""
        key = (set_id, tuple(items), palette)
        if key in self.builds:
            raise ValueError(f'{key}: сочетание уже добавлено')
        found = {file: self._result(file, path) for file, path in sorted(packages.items())}
        found = {file: n for file, n in found.items() if n is not None}
        if not found:
            raise ValueError(f'{key}: сочетание ничего не меняет в файлах игры')
        same = next((k for k, v in self.builds.items() if v == found), None)
        if same:
            raise ValueError(f'{key}: те же файлы, что у {same}; окно не отличит их друг от друга')
        self.builds[key] = found

    def finish(self, art=None, art_dir=None):
        """Пишет папку целиком рядом и подменяет старую. art — описание картинок окна, art_dir — где лежат их файлы."""
        want = combinations(self.sets, self.palettes)
        missing, extra = [k for k in want if k not in self.builds], [k for k in self.builds if k not in want]
        if missing or extra:
            raise ValueError(f'комплект не полон: нет {len(missing)} сочетаний {missing[:3]}, лишних {len(extra)} {extra[:3]}')
        base = len(self.pool.data)

        def in_file(entry):     # раскладки ложатся в файл вслед за складом
            return {**entry, 'results': [{**r, 'patch': [r['patch'][0] + base, r['patch'][1]]} for r in entry['results']]}
        meta = {'format': FORMAT, **self.meta, 'data': DATA, 'pool': base,
                'palettes': [dataclasses.asdict(p) for p in self.palettes],
                'sets': [dataclasses.asdict(s) for s in self.sets],
                'files': {file: in_file(entry) for file, (_, _, entry) in sorted(self.files.items()) if entry['results']},
                'builds': [{'set': s, 'items': list(items), 'palette': p, 'files': self.builds[s, items, p]}
                           for s, items, p in want]}
        if art:
            meta['art'] = art
        text = json.dumps(meta, ensure_ascii=False, separators=(',', ':'))
        tmp = self.out_dir + '.tmp'
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
        with open(os.path.join(tmp, DATA), 'wb') as f:
            f.write(self.pool.data)
            f.write(self.patches)
        for name in sorted(art_files(art)) if art else ():
            shutil.copyfile(os.path.join(art_dir, name), os.path.join(tmp, name))
        # skin.json — последним: переключатель читает папку, как только в ней появляется описание
        with open(os.path.join(tmp, 'skin.json'), 'w', encoding='utf-8') as f:
            f.write(text)
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        os.replace(tmp, self.out_dir)
        return json.loads(text)


def art_files(art):
    """Имена всех картинок в описании art."""
    if isinstance(art, dict):
        own = {art['file']} if isinstance(art.get('file'), str) else set()
        return own.union(*(art_files(v) for v in art.values()))
    return set()
