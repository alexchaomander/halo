"""Single-node reproduction. No uploads. Keep results outside the checkout."""
import json,time,sys,subprocess,os
from pathlib import Path
from native import options,backbone,load_rows,write,BASE,REV
import torch
from eval_route import evaluate,attach
def main():
 p=options()
 p.add_argument('--recipe',type=Path,required=True)
 p.add_argument('--all',action='store_true')
 a=p.parse_args()
 assert a.device=='cuda' and torch.cuda.is_available()
 start=time.time()
 root=Path(__file__).resolve().parent
 out=a.out.resolve()
 out.mkdir(parents=True,exist_ok=False)
 def step(script,*args):
  print('ROUTE',script,'start',round(time.time()-start,1),flush=True)
  subprocess.run([sys.executable,str(root/script),'--base',a.base,'--bs',str(a.bs),'--data',a.data,*map(str,args)],check=True) if script=='native.py' else subprocess.run([sys.executable,str(root/script),'--data',a.data,*map(str,args)],check=True)
  print('ROUTE',script,'done',round(time.time()-start,1),flush=True)
 seeds=[2101,2102,2103]
 step('native.py','--out',out/'cache')
 for seed in seeds if a.all else seeds[:1]:
  step('train.py','--recipe',a.recipe,'--seed',seed,'--out',out/'fits'/str(seed),'--cache',out/'cache',*(['--controls'] if a.all else []))
 duration=time.time()-start
 print('ROUTE evaluation starting',round(duration,1),flush=True)
 rows=load_rows(a.data,'test')
 tok,m,choices=backbone(a.base,a.device)
 reports={}
 def score(k,s):
  result=evaluate(tok,m,choices,rows,a.device,a.bs,s)
  reports[k]=result
  print('ROUTE',k,result['correct'],result['valid'],result['free_correct'],flush=True)
 for s in seeds:score('base-'+str(s),s)
 for s in seeds if a.all else seeds[:1]:
  for arm in (['robust','raw','average'] if a.all else ['robust']):
   name=arm+str(s)
   path=out/'fits'/str(s)
   if a.all:path=path/arm
   m=attach(m,path,name)
   for e in (seeds if name=='robust2101' else [s]):score(name+'-'+str(e),e)
 report=dict(base=BASE,revision=REV,bs=a.bs,training_seconds=duration,total_seconds=time.time()-start,hardware=torch.cuda.get_device_name(0),torch=torch.__version__,scores=reports)
 write(out/'evaluation.json',json.dumps(report,sort_keys=True).encode())
 print('ROUTE complete',round(time.time()-start,2),flush=True)
if __name__=='__main__':main()
