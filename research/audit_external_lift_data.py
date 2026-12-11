"""Inspect official public PH/MH raw datasets locally. No robot/GPU/server execution."""
from pathlib import Path
import concurrent.futures
import hashlib
import io
import json
import sys
import time
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.analysis_dependencies'))
import h5py
import numpy as np

OUT=ROOT/'analysis/external_lift_data_audit_20261125'
EXPECTED={'ph':('68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37',36699586),
          'mh':('4cdea7fdf9db579cdeb1f9b027733e1f1bf96b85d1106ad1ebfa251c7f27b071',42784716)}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def download(kind):
    path=OUT/f'lift_{kind}_raw_v15.hdf5';expected,size=EXPECTED[kind]
    if path.exists():assert path.stat().st_size==size and sha(path)==expected;return path
    url=f'https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/v1.5/lift/{kind}/demo_v15.hdf5?download=true&inspection={time.time_ns()}'
    partial=path.with_suffix('.partial.hdf5')
    with urllib.request.urlopen(url,timeout=45) as response,partial.open('wb') as f:
        count=0
        while True:
            block=response.read(1024*1024)
            if not block:break
            count+=len(block);assert count<=size;f.write(block)
    assert partial.stat().st_size==size and sha(partial)==expected
    partial.replace(path)
    return path


def trajectory_hash(group):
    h=hashlib.sha256()
    for key,dtype in [('actions',np.float32),('states',np.float64)]:
        a=np.ascontiguousarray(group[key][:].astype(dtype));h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        paths=dict(zip(['ph','mh'],pool.map(download,['ph','mh'])))
    report=dict(status='downloaded_and_locally_inspected_public_raw_files',files={})
    for kind,path in paths.items():
        with h5py.File(path,'r') as f:
            names=sorted(f['data'],key=lambda n:int(n.split('_')[-1]))
            env=json.loads(f['data'].attrs['env_args'])
            masks={k:f['mask'][k].asstr()[:].tolist() for k in f.get('mask',{})}
            lengths={n:len(f['data'][n]['actions']) for n in names}
            action_shapes=sorted({tuple(f['data'][n]['actions'].shape[1:]) for n in names})
            state_shapes=sorted({tuple(f['data'][n]['states'].shape[1:]) for n in names})
            report['files'][kind]=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),
                source=f'https://huggingface.co/datasets/robomimic/robomimic_datasets/blob/main/v1.5/lift/{kind}/demo_v15.hdf5',
                demos=len(names),frames=sum(lengths.values()),action_shapes=action_shapes,state_shapes=state_shapes,
                environment_metadata=env,first_demo_keys=list(f['data'][names[0]]),mask_counts={k:len(v) for k,v in masks.items()},
                masks=masks,lengths=lengths)
    with h5py.File(paths['ph'],'r') as ph,h5py.File(paths['mh'],'r') as mh:
        ph_hash={trajectory_hash(g):n for n,g in ph['data'].items()}
        duplicates=[dict(mh_demo=n,ph_demo=ph_hash[trajectory_hash(g)]) for n,g in mh['data'].items() if trajectory_hash(g) in ph_hash]
        ph_initial=[(n,g['states'][0]) for n,g in ph['data'].items()]
        initial_overlaps=[]
        for n,g in mh['data'].items():
            state=g['states'][0]
            matches=[name for name,v in ph_initial if v.shape==state.shape and np.allclose(v[1:],state[1:],atol=1e-10,rtol=0)]
            if matches:initial_overlaps.append(dict(mh_demo=n,ph_demos=matches))
        kwargs_a=report['files']['ph']['environment_metadata'];kwargs_b=report['files']['mh']['environment_metadata']
        diffs=[]
        def compare(a,b,p='env'):
            if isinstance(a,dict) and isinstance(b,dict):
                for k in sorted(set(a)|set(b)):compare(a.get(k,'<missing>'),b.get(k,'<missing>'),p+'.'+k)
            elif a!=b:diffs.append(dict(field=p,ph=a,mh=b))
        compare(kwargs_a,kwargs_b)
        report['environment_differences']=diffs
        report['exact_PH_MH_trajectory_overlap']=duplicates
        report['PH_MH_initial_physical_state_overlap']=initial_overlaps
        with zipfile.ZipFile(Path.home()/'Downloads/common_validation_latest.zip') as z:
            prefix=next(n[:-len('plan.json')] for n in z.namelist() if n.count('/')==1 and n.endswith('/plan.json'))
            with np.load(io.BytesIO(z.read(prefix+'predictions/noaug_seed1.npz')),allow_pickle=False) as a:
                matched=[]
                for d in dict.fromkeys(a['demo_ids'].tolist()):
                    cached=a['targets'][a['demo_ids']==d];official=ph['data'][d]['actions'][:].astype(np.float32)
                    assert np.array_equal(cached,official),f'Original PH source mismatch: {d}'
                    matched.append(d)
                report['original_20_validation_action_traces_match_downloaded_PH']=matched
    (OUT/'verified_external_data_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    summary={k:v for k,v in report.items() if k!='files'}
    summary['files']={k:{a:b for a,b in v.items() if a not in ['masks','lengths','environment_metadata']} for k,v in report['files'].items()}
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
