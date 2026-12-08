"""Сверяет собранный пакет с оригиналом: размер файла и то, что вне меша Tremor_A не изменился ни один байт."""
import os, sys
from donor import ROOT
from mkx_package import Package
orig = Package.load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'))
for v in sys.argv[1:]:
    path = f'build/{v}/CHAR_Tremor_A.xxx'
    new = Package.load(path)
    e = next(x for x in orig.exports if x.name == 'Tremor_A' and x.class_name == 'SkeletalMesh')
    same_out = orig.data[:e.offset] == new.data[:e.offset] and orig.data[e.offset + e.size:] == new.data[e.offset + e.size:]
    diff = sum(a != b for a, b in zip(orig.data[e.offset:e.offset + e.size], new.data[e.offset:e.offset + e.size]))
    print(v, 'file size equal:', os.path.getsize(path) == os.path.getsize(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')), '| bytes outside the mesh identical:', same_out, '| changed bytes inside the mesh:', diff, 'of', e.size)
