from scripts.m6_inventory import run,FIELDS
from pathlib import Path
from tempfile import TemporaryDirectory
import json,numpy as np

def test_inventory():
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        a=d/'seamless_interaction/assets'
        a.mkdir(parents=True)
        stem='V00_S01_I0002_P0027A'
        (a/'filelist.csv').write_text('filename,has_annotation_1p,has_annotation_3p\n'+stem+'.npz,1,0\n')
        p=d/(stem+'.npz')
        np.savez(p,**{FIELDS[0]:np.ones((3,2))*.5,FIELDS[1]:[1.,np.nan,0.]})
        p.with_suffix('.json').write_text('{"1P-IS":[{"text":"private content"}]}')
        m=d/'manifest.csv'
        m.write_text(f'listener_file,group\n{p},train\n{p},train\n')
        r=run(m,d)
        assert r['rows']==2 and r['listeners']==1
        assert r['filelist']['flag_counts']['has_annotation_1p']==1
        assert r['counts']['usable_fields_2']==1
        assert r['counts'][FIELDS[1]+' nonfinite_values']==1
        assert 'private content' not in json.dumps(r)
