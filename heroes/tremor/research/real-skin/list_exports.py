import sys, os, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'tools')))
from mkx_package import Package
p = Package.load(sys.argv[1])
c = collections.Counter(e.class_name for e in p.exports)
print('exports', len(p.exports), 'names', len(p.names), 'data', len(p.data))
for k, v in c.most_common(): print(f'{v:5} {k}')
flt = sys.argv[2:] 
for e in p.exports:
    if not flt or any(f.lower() in e.class_name.lower() or f.lower() in e.name.lower() for f in flt):
        print(f'{e.class_name:30} {e.name:60} off={e.offset:#x} size={e.size}')
