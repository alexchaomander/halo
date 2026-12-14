"""Render the 82,944 independently graded messages offline. No network access."""
import random,json,hashlib,sys
from pathlib import Path
def render(ti,i,request,names,a,v):
 rng=random.Random(801018+ti*180+i)
 codes=rng.sample(range(100,1000),3)
 order=[0,1,2];rng.shuffle(order)
 fmt,reverse=divmod(v,2)
 if reverse:order.reverse()
 if fmt>=2:codes=codes[1:]+codes[:1]
 directory='; '.join(str(codes[j])+' = '+names[j] for j in order)
 action=names[a] if fmt%2==0 else str(codes[a])
 return f'Request: {request}\nLocal directory: {directory}.\nFINAL action: {action}'
def records(data):
 g=json.loads((data/'grades.json').read_bytes())
 rows=list(map(json.loads,(data/'train.jsonl').read_text().splitlines()))
 for ti,(task,_,names) in enumerate(g['tasks']):
  for i,rec in enumerate(g['data'][task]):
   row=rows[ti*144+i]
   assert row['task']==task and row['names']==names and hashlib.sha256(row['text'].encode()).hexdigest()==rec['digest']
   for a,bits in enumerate(rec['votes']):
    for v in range(8):
     content=render(ti,i,row['text'],names,a,v)
     for r in range(2):
      k=4*v+2*r
      yield dict(task=task,i=i,a=a,variant=v,repeat=r,content=content,reward=list(map(int,bits[k:k+2])))
if __name__=='__main__':
 for row in records(Path(sys.argv[1])):print(json.dumps(row,ensure_ascii=False))
