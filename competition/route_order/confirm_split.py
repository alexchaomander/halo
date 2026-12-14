"""Use all eligible requests left over after the initial screen."""
from build import *
def split(src,data):
 assert sha(src)=='36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0'
 s=json.loads(src)
 norm=lambda x:re.sub('[^a-z0-9]','',x.lower())
 tokens=lambda x:set(re.findall('[a-z0-9]+',x.lower()))
 earlier=[x for x,k in s['test']+s['val']]+[json.loads(line)['text'] for f in ('train.jsonl','eval.jsonl') for line in (data/f).read_bytes().splitlines()]
 tasks=json.loads((data/'grades.json').read_bytes())['tasks']
 lookup={c:(t,a,names) for t,codes,names in tasks for a,c in enumerate(codes)}
 norms=list(map(norm,earlier));seen=set(norms)
 sets=list(map(tokens,earlier))
 out=[]
 for x,c in sorted(s['train'],key=lambda z:sha(('route-confirm-1/'+z[0]).encode())):
  if c not in lookup or norm(x) in seen:continue
  t,a,names=lookup[c];tok=tokens(x)
  if not tok or process.extractOne(norm(x),norms,scorer=fuzz.ratio,score_cutoff=85):continue
  if any(len(tok&w)>=.8*len(tok|w) for w in sets):continue
  out.append(dict(text=x,names=names,task=t,answer=a,split='confirm'))
  seen.add(norm(x));norms.append(norm(x));sets.append(tok)
 return ''.join(jd(z)+'\n' for z in out).encode()
if __name__=='__main__':
 src,data=map(Path,sys.argv[1:])
 b=split(src.read_bytes(),data)
 f=data/'confirm.jsonl'
 if f.exists():assert f.read_bytes()==b
 else:
  with f.open('xb') as h:h.write(b)
