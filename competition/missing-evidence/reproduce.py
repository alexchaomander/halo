"""Single invocation from a clean Halo image. Never acquires a token or uploads files."""
import argparse, hashlib, json, tempfile, subprocess, sys
from pathlib import Path
from evaluate import datasets, require, run
from compare import analyze
ROOT=Path(__file__).resolve().parent
def stage(kind,repo,files,mirror):
    result={}
    for name,expected in files.items():
        if mirror:
            data=(mirror/kind/name).read_bytes()
        else:
            from huggingface_hub import hf_hub_download
            file=hf_hub_download(repo_id=repo,repo_type=kind,filename=name,token=False)
            data=Path(file).read_bytes()
        require(hashlib.sha256(data).hexdigest()==expected,'Unexpected file '+name)
        result[name]=data
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['compare','base','adapter','audit','inputs','train'])
    ap.add_argument('--local',type=Path,help='offline mirror with dataset/ and model/ directories')
    a=ap.parse_args()
    index=json.loads((ROOT/'inputs.json').read_bytes())
    if a.action=='base':
        print(json.dumps(run('base',None)[0],indent=2))
        return
    if a.action in ('train','audit','inputs'):
        info=index['dataset']
        data=stage('dataset',info['id'],info['files'],a.local)
        expected={k:v for k,v in datasets().items()}
        require(json.loads(data['eval.json'])==expected,'evaluation generator mismatch')
        if a.action=='train':
            root=Path('/tmp/missing-evidence')
            root.mkdir()
            (root/'M8.jsonl').write_bytes(data['M8.jsonl'])
            (root/'M8.yaml').write_bytes((ROOT/'M8.yaml').read_bytes())
            subprocess.run([sys.executable,'/workspace/scripts/training/grpo/offline.py',str(root/'M8.yaml')],cwd='/workspace',check=True)
            return
        if a.action=='audit':
            observed=analyze(json.loads(data['scores.json']))
            require(observed==json.loads((ROOT/'measurements.json').read_bytes()),'score replay')
            print('Paired replay verified',observed['continuation']['vs_base'])
    info=index['model']
    files=stage('model',info['id'],info['files'],a.local)
    if a.action in ('audit','inputs'):
        print('File integrity and generated evaluation sets verified')
        return
    with tempfile.TemporaryDirectory() as d:
        for n,b in files.items():(Path(d)/n).write_bytes(b)
        stats,_=run('both' if a.action=='compare' else 'adapter',d,a.action=='compare')
        print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
