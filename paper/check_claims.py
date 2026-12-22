"""Static evidence checks for the revised manuscript. Never run model inference."""
from pathlib import Path
import json
import re
import math

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
main = (PAPER / 'main.tex').read_text()
sources = [main, (PAPER / 'revised/campaign_appendix.tex').read_text(),
           (PAPER / 'revised/appendix.tex').read_text(),
           (PAPER / 'revised/checklist.tex').read_text()]
all_text = '\n'.join(sources)
labels = set(re.findall(r'\\label\{([^}]+)\}', all_text))
refs = set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', all_text))
assert not refs - labels, 'Unresolved labels: ' + str(refs - labels)
bib = (PAPER / 'revised/references.bib').read_text()
keys = set(re.findall(r'@\w+\{([^,]+)', bib))
cites = {k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', all_text) for k in group.split(',')}
assert not cites - keys, 'Unresolved citations: ' + str(cites - keys)
for group in re.findall(r'(?:\\input\{|@@input\\endcsname\s+)(revised/[^}\s]+)', all_text):
    assert (PAPER / group).is_file(), group
for img in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', all_text):
    assert any((PAPER / p / img).is_file() for p in ['', 'revised', 'revised/figures']), img
r = json.loads((PAPER / 'revised/data/revision/build_receipt.json').read_text())
assert r['canonical_headlines_verified']
assert sum(x['rows'] for x in r['sources']) == 324000
assert not r['test_episodes_rescored'] and not r['models_loaded'] and not r['simulators_run']
head = json.loads((ROOT / 'experiments/runs/canonical_counterfactual/headline.json').read_text())['rows']
def point(h):
    return next(x for x in head if x['regime']=='mpm_high_test' and x['model']=='vicreg_action' and x['protocol']=='open_loop' and x['horizon']==h)
assert round(point(1)['cosine'],3)==.618
assert round(point(10)['cosine'],3)==.308
assert round(point(10)['response_ratio'],3)==1.138
confirmation=json.loads((PAPER/'revised/data/revision/goal_equivalence_v1.json').read_text())['confirmation']
assert confirmation['object_effect_confirmed'] and confirmation['masks_remove_confirmed']
assert not confirmation['positive_pilot_confirmed']
assert 'squared-response ratio' in main and 'not camera RGB' in main
assert 'not' in (PAPER/'revised/checklist.tex').read_text()
# Verify the stated decomposition for representative aligned, orthogonal,
# opposite, and over/under-scaled responses; no identity between medians.
for ratio,cosine in [(1,1),(1,0),(1,-1),(.3,.5),(1.4,-.2)]:
    direct=1+ratio**2-2*ratio*cosine
    decomposed=(ratio*cosine-1)**2+ratio**2*(1-cosine**2)
    assert math.isclose(direct,decomposed,abs_tol=1e-12)
print('Verified citation/label/asset resolution, saved canonical claims, negative pilot gate, and response-metric identity. No checkpoint evaluated.')
