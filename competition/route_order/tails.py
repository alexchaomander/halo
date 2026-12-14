"""Exploratory decomposition requested by the research question. No fitting."""
from layout import *
from collections import Counter
import sys
def decompose(data,report):
 rows=requests(data)
 groups=Counter(z['task'] for z in rows)
 b=report['scores']['base-2101']['correct_per_request']
 result={}
 for k,s in report['scores'].items():
  if k!='base-2101' and not (k.startswith('combined') and k.endswith('-2101')):continue
  x=s['correct_per_request']
  table=[[0]*7 for _ in range(7)]
  nets=Counter()
  for r,u,v in zip(rows,b,x):
   table[u][v]+=1
   nets[r['task']]+=int(v==6)-int(u==6)
  top=sorted(groups,key=lambda t:(-nets[t],t))[:2]
  selected=sum(nets[t] for t in top)
  result[k]=dict(correct_count_histogram=[x.count(i) for i in range(7)],transition_rows_base=table,
                 always_same_wrong=s['consistent']-s['all_six'],largest_two=top,net_top_two=selected,
                 remaining_net=sum(nets.values())-selected,remaining_n=sum(groups[t] for t in groups if t not in top),
                 new_zero=sum(u>0 and v==0 for u,v in zip(b,x)),recovered_from_zero=sum(u==0 and v>0 for u,v in zip(b,x)))
 return result
if __name__=='__main__':
 print(json.dumps(decompose(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes())),indent=2))
