"""Check dependencies of the shortened manuscript before packaging."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
files = [ROOT/'main.tex']
seen = set()
for file in files:
    if file in seen:
        continue
    seen.add(file)
    text = file.read_text()
    # Only real input directives; comments cannot create dependencies.
    text = re.sub(r'(?<!\\)%[^\n]*', '', text)
    for name in re.findall(r'\\input\{([^}]+)\}', text):
        path = ROOT/(name if Path(name).suffix else name+'.tex')
        assert path.is_file(), f'Missing input: {path}'
        if path not in files:
            files.append(path)
text = '\n'.join(re.sub(r'(?<!\\)%[^\n]*', '', f.read_text()) for f in files)
labels = Counter(re.findall(r'\\label\{([^}]+)\}', text))
assert all(n==1 for n in labels.values()), [k for k,n in labels.items() if n>1]
refs = set()
for targets in re.findall(r'\\(?:[cC]ref|eqref|ref|pageref)\{([^}]+)\}', text):
    refs.update(k.strip() for k in targets.split(','))
assert refs <= labels.keys(), sorted(refs-labels.keys())
figures = set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', text))
for name in figures:
    assert (ROOT/name).is_file(), f'Missing figure: {name}'
bibkeys = set(re.findall(r'@\w+\s*\{\s*([^,]+)', (ROOT/'references.bib').read_text()))
cites = set()
for targets in re.findall(r'\\cite\w*\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}', text):
    cites.update(k.strip() for k in targets.split(','))
assert cites <= bibkeys, sorted(cites-bibkeys)
abstract_hash = hashlib.sha256((ROOT/'abstract-rescoped.tex').read_bytes()).hexdigest()
assert abstract_hash=='2ba35c0374704516f7b8cdf9f9bfb60d10efc446dc3f52f5575c3169297c8f38'
result = {'input_files':[f.name for f in files], 'labels':len(labels),
          'cross_reference_targets':len(refs), 'cited_works':len(cites),
          'figures':sorted(figures), 'abstract_unchanged':True,
          'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
(ROOT/'source_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(f'Passed: {len(files)} inputs, {len(refs)} reference targets, {len(cites)} citations, {len(figures)} figures; abstract unchanged.')
