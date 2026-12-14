"""Audit full-network predictions and matched controls. No network calls."""
import argparse,json,hashlib,itertools,math
from pathlib import Path
from collections import Counter
import numpy as np
from safetensors.numpy import load_file
def load(f):return json.loads(f.read_bytes())
def check(root,data):
 report=load(root/'evaluation.json')
 assert report['hardware'].endswith('H200') and report['revision']=='fb3313d27dd71163eb24636a1845883489b542f2'
 f=data/'eval.jsonl'
 assert hashlib.sha256(f.read_bytes()).hexdigest()=='9727420e0aca06ad8e0828f342e2bd4b3a2e9ae7ff19fcc254b8573cc9d9ecdf'
 rows=[r for r in map(json.loads,f.read_text().splitlines()) if r['split']=='test']
 y=np.array([r['answer'] for r in rows])
 t=np.array([r['task'] for r in rows])
 assert len(rows)==432 and len(set(t))==12 and set(Counter(t).values())=={36}
 seeds=[2101,2102,2103]
 arms=['robust','average','raw']
 scores=report['scores']
 pred={};counts={}
 for k,v in scores.items():
  z=np.array(v['predictions'])
  assert z.shape==(432,2) and v['seed']==int(k.split('-')[-1])
  assert v['count']==432 and np.all((z[:,0]>=0)&(z[:,0]<3)) and np.all((z[:,1]>=-1)&(z[:,1]<3))
  assert int(sum(y==z[:,0]))==v['correct'] and int(sum(y==z[:,1]))==v['free_correct'] and int(sum(z[:,1]>=0))==v['valid']
  pred[k]=z[:,0]
  counts[k]=[v['correct'],v['free_correct'],v['valid']]
 assert len(pred)==14
 for s in seeds:
  orders=set()
  for a in arms:
   p=root/'fits'/str(s)/a
   fit=load(p/'training.json')
   assert fit['seed']==s and fit['arm']==a and fit['epochs']==2 and fit['steps']==432 and fit['lr']==.001
   orders.add(fit['order'])
   f=p/'adapter_model.safetensors'
   assert hashlib.sha256(f.read_bytes()).hexdigest()==fit['sha256']
   w=load_file(f)
   assert sorted(v.shape for v in w.values())==[(8,14336),(4096,8)] and all(np.isfinite(z).all() and z.any() for z in w.values())
  assert len(orders)==1
 def stat(left,right):
  a=np.stack([pred[left(s)] for s in seeds]);b=np.stack([pred[right(s)] for s in seeds])
  fixed=(a==y)&(b!=y);broken=(a!=y)&(b==y)
  delta=(a==y).astype(float)-(b==y).astype(float)
  by={q:float(delta[:,t==q].mean()*100) for q in sorted(set(t))}
  v=np.array(list(by.values()))
  perm=np.array(list(itertools.product([-1,1],repeat=len(v))))
  bs=np.random.default_rng(481).choice(v,(30000,12)).mean(1)
  return dict(points=delta.mean()*100,by_task=by,ci=np.quantile(bs,[.025,.975]).tolist(),p=float((abs(perm@v)>=abs(v.sum())-1e-8).mean()),fixed=fixed.sum(1).tolist(),broken=broken.sum(1).tolist())
 out={'counts':counts}
 out['released_vs_base']=stat(lambda s:'robust2101-'+str(s),lambda s:'base-'+str(s))
 for a in ['base','average','raw']:
  out['trained_vs_'+a]=stat(lambda s:f'robust{s}-{s}',lambda s:'base-'+str(s) if a=='base' else f'{a}{s}-{s}')
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('results',type=Path);p.add_argument('data',type=Path)
 a=p.parse_args()
 print(json.dumps(check(a.results,a.data),indent=2))
