"""Recompute each endpoint and matched comparison from recorded predictions."""
from layout import *
import sys,hashlib,json
import numpy as np
from collections import Counter
from safetensors.numpy import load_file
def load(p):return json.loads(p.read_bytes())
def verify(root,data,weights=True):
 report=load(root/'evaluation.json')
 assert report['hardware'].endswith('H200') and report['bs']==16 and report['revision']=='fb3313d27dd71163eb24636a1845883489b542f2'
 rows=requests(data)
 y=np.asarray([r['answer'] for r in expand(rows)])
 task=np.array([r['task'] for r in rows])
 names=sorted(set(task.tolist()))
 assert len(names)==12 and len(set((r['task'],r['answer']) for r in rows))==36
 scores=report['scores']
 n=len(rows)
 summary={}
 bname='base-2101'
 fname='combinedrobust-2101'
 expected={'base-'+str(s) for s in SEEDS}|{'combinedrobust-'+str(s) for s in SEEDS}|{'combined'+a+'-2101' for a in ARMS}|{a+str(s)+'-'+str(s) for s in SEEDS for a in ARMS}
 assert set(scores)==expected
 hits={}
 for k,v in scores.items():
  xy=np.asarray(v['predictions'])
  assert v['seed']==int(k.split('-')[-1]) and len(y)==v['count']==n*6 and xy.shape==(n*6,2)
  assert xy.dtype.kind=='i' and ((xy[:,0]>=0)&(xy[:,0]<3)&(xy[:,1]>=-1)&(xy[:,1]<3)).all()
  assert int(sum(y==xy[:,0]))==v['correct'] and int(sum(y==xy[:,1]))==v['free_correct'] and int(sum(xy[:,1]>=0))==v['valid']
  rec=stats(v,rows)
  assert all(rec[key]==v[key] for key in rec)
  hits[k]=np.array(rec['correct_per_request'])==6
  summary[k]={x:v[x] for x in ['all_six','consistent','correct','free_correct','valid']}
 if weights:
  for s in SEEDS:
   orders=set()
   for arm in ARMS:
    p=root/'fits'/str(s)/arm
    z=load(p/'training.json')
    assert z['seed']==s and z['arm']==('robust' if arm=='fixed' else arm) and z['steps']==432 and z['epochs']==2 and z['lr']==.001
    orders.add(z['order'])
    assert digest((p/'adapter_model.safetensors').read_bytes())==z['sha256']
   assert len(orders)==1
  for arm in ARMS:
   folders=[root/'fits'/str(s)/arm for s in SEEDS]
   dest=root/'merged'/arm
   L=[load_file(p/'adapter_model.safetensors') for p in folders]
   w=load_file(dest/'adapter_model.safetensors')
   assert sorted(v.shape for v in w.values())==[(24,14336),(4096,24)]
   for k,v in w.items():
    assert np.isfinite(v).all() and np.array_equal(v,np.concatenate([z[k] for z in L],0 if 'lora_A' in k else 1))
   for p in folders:
    cfg=load(p/'adapter_config.json')
    assert cfg['lora_alpha']==16 and cfg['r']==8 and dict(cfg,r=24)==load(dest/'adapter_config.json')
 def compare(control):
  a=hits[fname];b=hits[control];d=a.astype(int)-b.astype(int)
  net=np.array([d[task==t].sum() for t in names])
  cnt=np.array([(task==t).sum() for t in names])
  by={t:dict(total=int(m.sum()),base=int(b[m].sum()),candidate=int(a[m].sum()),fixed=int((d[m]==1).sum()),broken=int((d[m]==-1).sum())) for t in names for m in [task==t]}
  ix=np.random.default_rng(481).integers(12,size=(30000,12))
  boot=100*net[ix].sum(1)/cnt[ix].sum(1)
  flips=np.asarray(list(itertools.product([-1,1],repeat=12)))
  return dict(by_task=by,points=float(d.mean()*100),ci=np.quantile(boot,[.025,.975]).tolist(),p=float((abs(flips@net)>=abs(net.sum())).mean()),fixed=int((d==1).sum()),broken=int((d==-1).sum()),leave_one_out_min=float(min(100*(net.sum()-net)/(n-cnt))))
 return dict(n=n,counts=summary,versus={k:compare(k) for k in [bname]+['combined'+a+'-2101' for a in ARMS[1:]]})
if __name__=='__main__':
 print(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2]),'--predictions-only' not in sys.argv),indent=2))
