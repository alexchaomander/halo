"""One interface for a full base model or any released PEFT adapter."""
import json,random,time,contextlib
import torch
from native import BASE,REV,TARGET,backbone,load_rows,batches,write,options
from peft import PeftModel
from pathlib import Path
def attach(m,path,name):
 if isinstance(m,PeftModel):
  m.load_adapter(str(path),adapter_name=name,is_trainable=False)
 else:
  m=PeftModel.from_pretrained(m,str(path),adapter_name=name,is_trainable=False)
 m.set_adapter(name)
 assert sum('lora_' in k and '.'+name+'.' in k for k,_ in m.named_parameters())==2
 return m.eval()
@torch.no_grad()
def evaluate(t,m,choices,rows,dev,bs,seed):
 # Greedy decoding. Seed varies only the order of processing, never the labels.
 perm=list(range(len(rows)))
 random.Random(seed).shuffle(perm)
 preds=[None]*len(rows)
 for lo,args,last in batches(t,[rows[i] for i in perm],dev,bs):
  # Use the actual transformer tower with the adapter installed. No cached logits.
  base=m.get_base_model() if isinstance(m,PeftModel) else m
  states=base.model.language_model(**args).last_hidden_state
  logits=base.lm_head(states[torch.arange(len(last),device=dev),last]).float()
  assert torch.isfinite(logits).all()
  for j,(route,free) in enumerate(zip(logits[:,choices].argmax(-1).tolist(),logits.argmax(-1).tolist())):
   preds[perm[lo+j]]=[route,choices.index(free) if free in choices else -1]
 return summarize(preds,rows,seed)
def summarize(preds,rows,seed):
 assert len(preds)==len(rows) and all(0<=p[0]<=2 and -1<=p[1]<=2 for p in preds)
 return dict(seed=seed,count=len(rows),correct=sum(p[0]==r['answer'] for p,r in zip(preds,rows)),free_correct=sum(p[1]==r['answer'] for p,r in zip(preds,rows)),valid=sum(p[1]>=0 for p in preds),predictions=preds)
def main():
 p=options();p.add_argument('--model',required=True);p.add_argument('--seed',type=int,required=True)
 a=p.parse_args();torch.manual_seed(a.seed)
 t,m,choices=backbone(a.base,a.device)
 if a.model!=BASE:m=attach(m,a.model,'candidate')
 z=evaluate(t,m,choices,load_rows(a.data,'test'),a.device,a.bs,a.seed)
 write(a.out,json.dumps(z).encode())
 print('accuracy',z['correct']/z['count'])
if __name__=='__main__':main()
