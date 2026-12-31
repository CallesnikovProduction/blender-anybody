"""Compare independent cold witness files from a published archive.
All private native witness values remain local. Emits aggregate checks.
"""
import argparse
import json
from pathlib import Path

def read(path):
    return json.loads(path.read_text())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, nargs=2, required=True)
    p.add_argument("--final", type=Path, nargs=2, required=True)
    p.add_argument("--prior-native", type=Path, nargs=2, required=True)
    p.add_argument("--final-native", type=Path, nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists()
    current, payload, results = [], [], []
    for old_path, new_path, on_path, nn_path in zip(a.prior,a.final,a.prior_native,a.final_native):
        old, new, on, nn = map(read,(old_path,new_path,on_path,nn_path))
        assert old['active']==new['active'] and new['active'].startswith("01 |")
        assert old['version']==new['version']=="4.3.2"
        assert len(old['scenes']) == 31 and len(new['scenes']) == 32
        assert all(new['scenes'][k] == v for k,v in old['scenes'].items()),"History changed"
        assert new['resources'] == {'images':0,'libraries':0,'texts':0,'paths':[],'weak_links':0}
        assert all(nn['scenes'][k] == v for k,v in on['scenes'].items()),"Historical native payload changed"
        assert set(nn['scenes'])==set(on['scenes'])|{'32'}
        current.append(next(v for k,v in new['scenes'].items() if k.startswith("32 |")))
        payload.append(nn['scenes']['32'])
        results.append({'source_sha':nn['source_sha'],'history_exact':31,'self_contained':True})
    assert current[0]==current[1], "Final scene guard mismatch between editions"
    assert payload[0]==payload[1], "Final scene native mismatch between editions"
    a.out.write_text(json.dumps({'editions':results,'scene32_cross_edition_exact':True},indent=2)+'\n')

if __name__=="__main__":
    main()
