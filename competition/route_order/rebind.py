"""Matched Halo offline GRPO fits and full-model measurement."""
import sys,json,os,time,subprocess,torch,gc
from pathlib import Path
from safetensors.torch import save,load_file
from native import options,write,backbone,capture,BASE,REV,digest
from layout import training,requests,ARMS,SEEDS
from score import score,attach
def merge(out,arm):
 folders=[out/'fits'/str(s)/arm for s in SEEDS]
 specs=[json.loads((p/'adapter_config.json').read_bytes()) for p in folders]
 assert specs[0]==specs[1]==specs[2] and specs[0]['r']==8 and specs[0]['lora_alpha']==16
 states=[load_file(p/'adapter_model.safetensors') for p in folders]
 # Concatenate the factors. Alpha stays fixed and the new rank divides
 # the sum of products by three. Never average A and B separately.
 state={k:torch.cat([s[k] for s in states],0 if 'lora_A' in k else 1) for k in states[0]}
 dest=out/'merged'/arm
 write(dest/'adapter_config.json',json.dumps(dict(specs[0],r=24),indent=2).encode())
 write(dest/'adapter_model.safetensors',save(state,metadata={'format':'pt'}))
 return dest
@torch.no_grad()
def cache(a,out):
 t,m,c=backbone(a.base,a.device)
 for fixed in ([False,True] if a.all else [False]):
  rows=training(a.data,fixed)
  d=capture(t,m,c,rows,a.device,a.bs)
  meta=dict(source=REV,split='train',rows=digest(json.dumps(rows,sort_keys=True).encode()))
  write(out/'cache'/('fixed' if fixed else 'shuffle'),save(d,metadata=meta))
def main():
 p=options();p.add_argument('--recipe',type=Path,required=True);p.add_argument('--all',action='store_true')
 a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
 start=time.time()
 assert a.device=='cuda' and torch.cuda.device_count()==1
 cache(a,out)
 gc.collect();torch.cuda.empty_cache()
 arms=ARMS if a.all else ['robust']
 for s in SEEDS:
  subprocess.run([sys.executable,str(Path(__file__).with_name('fit_layout.py')),'--data',a.data,'--recipe',str(a.recipe),'--cache',str(out/'cache'),'--out',str(out/'fits'/str(s)),'--seed',str(s),*(['--all'] if a.all else [])],check=True)
  print('ROUTE trained',s,round(time.time()-start,1),flush=True)
 for arm in arms:merge(out,arm)
 duration=time.time()-start
 rows=requests(a.data)
 t,m,c=backbone(a.base,a.device)
 reports={}
 def measure(name,seed):
  z=score(t,m,c,rows,a,seed)
  reports[name+'-'+str(seed)]=z
  print('ROUTE measured',name,seed,round(time.time()-start,1),flush=True)
 for s in SEEDS:measure('base',s)
 for arm in arms:
  name='combined'+arm
  m=attach(m,out/'merged'/arm,name)
  for s in SEEDS if arm=='robust' else SEEDS[:1]:measure(name,s)
  if a.all:
   for s in SEEDS:
    name=arm+str(s)
    m=attach(m,out/'fits'/str(s)/arm,name)
    measure(name,s)
 report=dict(base=BASE,revision=REV,bs=a.bs,training_seconds=duration,total_seconds=time.time()-start,hardware=torch.cuda.get_device_name(0),torch=torch.__version__,scores=reports)
 write(out/'evaluation.json',json.dumps(report,separators=(',',':')).encode())
 print('ROUTE complete',round(time.time()-start,2),flush=True)
if __name__=='__main__':main()
