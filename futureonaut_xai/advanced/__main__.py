import argparse,json
from pathlib import Path
from . import run_lab, catalogue
p=argparse.ArgumentParser(description='Run an advanced Futureonaut lab. No datasets downloaded.')
p.add_argument('lab',nargs='?');p.add_argument('--config',default='{}',help='JSON overrides from manifest choices');p.add_argument('--out',default='advanced_results');p.add_argument('--list',action='store_true');a=p.parse_args()
if a.list or not a.lab:
    for x in catalogue()['labs']: print(x['id'], '—',x['title'],x['parameters'])
else:
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);t=run_lab(a.lab,**json.loads(a.config));t.export(out/f'{a.lab}.json');t.visualize(out/f'{a.lab}.html');print(f'{len(t.events)} observed events; exported to {out.resolve()}')
