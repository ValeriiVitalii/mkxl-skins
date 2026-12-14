"""Параметры материалов металла и кожи Тремора: числа, цвета, текстуры."""
import os
from donor import ROOT
from mkx_package import Package
import mkx_material

p = Package.load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'))
for mic in ('TR_A1_Metal_MIC', 'TR_A1_Metal_AP_MIC', 'TR_A1_Skin_MIC', 'TR_A1_Skin_T1_Crystal_MIC', 'TR_A1_Skin_T1_Granite_MIC'):
    print('==', mic)
    for fn in (mkx_material.scalar_params, mkx_material.vector_params):
        try: print('  ', fn.__name__, fn(p, mic))
        except Exception as e: print('  ', fn.__name__, 'ошибка:', e)
    try:
        slots = mkx_material._param_slots(p, mic, 'TextureParameterValues')
        print('   текстуры', slots if not isinstance(slots, dict) else list(slots))
    except Exception as e: print('   текстуры: ошибка', e)
