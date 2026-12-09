"""Пробник: параметры материалов ткани рубахи и кожи (шляпы) — оттенки, от которых зависит вид краски."""
import gear_lib as gl
import mkx_material
from mkx_package import Package

p = Package.load(gl.ORIG)
names = sorted({e.name for e in p.exports if e.class_name == 'MaterialInstanceConstant'})
print(names)
for mic in names:
    if 'RA_B' not in mic:
        continue
    print('==', mic)
    for fn in (mkx_material.scalar_params, mkx_material.vector_params):
        try:
            print('  ', fn.__name__, fn(p, mic))
        except Exception as ex:  # noqa: BLE001
            print('  ', fn.__name__, 'ошибка:', ex)
