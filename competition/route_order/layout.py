"""Bind actions to letters independently of the intent. Evaluate all bindings."""
from native import load_rows,digest
from pathlib import Path
import random,json,itertools
PERMS=list(itertools.permutations(range(3)))
ARMS=['robust','raw','average','random','fixed']
SEEDS=[2101,2102,2103]
CONFIRM='6a42272324d669e72785a87cd64d2b7bb37097bba86d457bfe2513a3febf7cf0'
def training(data,fixed):
 rows=load_rows(data,'train')
 if fixed:return rows
 out=[]
 for start in range(0,len(rows),144):
  group=rows[start:start+144]
  assert len({r['task'] for r in group})==1
  layouts=PERMS*24
  random.Random(103000+start).shuffle(layouts)
  informative=lambda v:max(v)>min(v)
  pool=[i for i,z in enumerate(group) if informative(z['average'])]
  keep=sum(informative(z['robust']) for z in group)
  chosen=set(random.Random(613000+start).sample(pool,keep))
  for i,(z,order) in enumerate(zip(group,layouts)):
   row=dict(z)
   for k in ('names','robust','raw','average'):row[k]=[z[k][j] for j in order]
   row['random']=row['average'] if i in chosen else [0.]*3
   out.append(row)
 return out
def requests(data):
 f=Path(data)/'confirm.jsonl'
 if not f.exists():
  from huggingface_hub import hf_hub_download
  f=Path(hf_hub_download(data,filename=f.name,repo_type='dataset',token=False))
 b=f.read_bytes()
 if digest(b)!=CONFIRM:raise ValueError('wrong confirmation set')
 return list(map(json.loads,b.splitlines()))
def expand(rows):
 return [dict(r,names=[r['names'][i] for i in order],answer=order.index(r['answer'])) for r in rows for order in PERMS]
def stats(result,rows):
 ps=result['predictions']
 assert len(ps)==len(rows)*6 and len(rows)==628
 actions=[[p[a] for p,a in zip(PERMS,[z[0] for z in ps[i:i+6]])] for i in range(0,len(ps),6)]
 correct=[sum(a==z['answer'] for a in ab) for ab,z in zip(actions,rows)]
 assert sum(correct)==result['correct']
 return dict(all_six=correct.count(6),consistent=sum(len(set(x))==1 for x in actions),correct_per_request=correct)
