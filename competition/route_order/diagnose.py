"""After-fit descriptive check only. Trainer never uses this reference lookup."""
import sys,json,hashlib
from pathlib import Path
from layout import training,ARMS
def diagnose(src,data):
 assert hashlib.sha256(src).hexdigest()=='36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0'
 tasks=json.loads((data/'grades.json').read_bytes())['tasks']
 by={c:names[i] for t,codes,names in tasks for i,c in enumerate(codes)}
 answers={x:by[k] for x,k in json.loads(src)['train'] if k in by}
 rows=training(data,False)
 out={}
 for arm in ARMS[:-1]:
  rec=dict(tied_all=0,tied_lead=0,unique_right=0,unique_wrong=0,below_top=0)
  for z in rows:
   v=z[arm]
   y=z['names'].index(answers[z['text']])
   lead=max(v);count=v.count(lead)
   rec['below_top']+=int(v[y]<lead)
   rec['tied_all' if count==3 else 'tied_lead' if count==2 else 'unique_right' if v[y]==lead else 'unique_wrong']+=1
  out[arm]=rec
 return out
if __name__=='__main__':print(json.dumps(diagnose(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2])),indent=2))
