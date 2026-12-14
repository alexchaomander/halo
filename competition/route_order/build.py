"""Rebuild text splits and rewards from pinned CLINC data and the released raw verdict matrix."""
import hashlib,json,random,re,sys
from pathlib import Path
from rapidfuzz import process,fuzz
def sha(b):return hashlib.sha256(b).hexdigest()
def jd(d):return json.dumps(d,ensure_ascii=False,separators=(',',':'),sort_keys=True)
def make(src,grades):
 assert sha(src)=='36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0'
 s=json.loads(src)
 norm=lambda x:re.sub('[^a-z0-9]','',x.lower())
 seen={norm(x) for x,t in s['test']+s['val']}
 train=[];evals=[];sources=[]
 for ti,entry in enumerate(grades['tasks']):
  t,codes,names=entry
  groups=[]
  for a,code in enumerate(codes):
   pool=[x for x,k in s['train'] if k==code]
   random.Random(99012+ti*3+a).shuffle(pool)
   z=[]
   for x in pool:
    if norm(x) in seen:continue
    seen.add(norm(x));z.append(x)
    if len(z)==48:break
   assert len(z)==48
   groups.append(z);sources.append((t,a,code,names))
  for i in range(144):
   x=groups[i%3][i//3];g=grades['data'][t][i]
   assert sha(x.encode())==g['digest']
   votes=g['votes']
   assert len(votes)==3 and all(len(a)==32 and set(a)<=set('01') for a in votes)
   avg=[v.count('1')/32 for v in votes]
   best=sorted(avg,reverse=True)
   robust=avg if best[0]-best[1]>=.375 else [0.,0.,0.]
   train.append(dict(task=t,text=x,names=names,raw=[int(v[0]) for v in votes],average=avg,robust=robust))
 def tokens(x):return set(re.findall('[a-z0-9]+',x.lower()))
 norms=[norm(x['text']) for x in train];sets=[tokens(x['text']) for x in train]
 for t,a,code,names in sources:
  pool=sorted((x for x,k in s['train'] if k==code and norm(x) not in seen),key=lambda x:sha(('third-1213/'+x).encode()))
  n=0
  for x in pool:
   tok=tokens(x)
   if not tok or norm(x) in seen:continue
   if process.extractOne(norm(x),norms,scorer=fuzz.ratio,score_cutoff=85):continue
   if any(len(tok&w)>=.8*len(tok|w) for w in sets):continue
   evals.append(dict(task=t,text=x,names=names,answer=a,split='dev' if n<8 else 'test'))
   seen.add(norm(x));norms.append(norm(x));sets.append(tok)
   n+=1
   if n==20:break
  if n!=20:raise ValueError((t,a,n))
 assert len(evals)==720 and len(train)==1728
 return {'train.jsonl':''.join(jd(x)+'\n' for x in train).encode(),'eval.jsonl':''.join(jd(x)+'\n' for x in evals).encode()}
if __name__=='__main__':
 src,grades,dest=map(Path,sys.argv[1:])
 for name,content in make(src.read_bytes(),json.loads(grades.read_bytes())).items():
  if (dest/name).exists():assert (dest/name).read_bytes()==content
  else:
   with (dest/name).open('xb') as f:f.write(content)
