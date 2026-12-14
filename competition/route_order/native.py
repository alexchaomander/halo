"""Terminal activations for training and full-model evaluation, with no evaluation cache."""
import argparse,os,time,hashlib,json,tempfile,random
from pathlib import Path
import torch
from safetensors.torch import save
from transformers import AutoModelForImageTextToText, AutoTokenizer
BASE='mistralai/Ministral-3-8B-Instruct-2512-BF16'
REV='fb3313d27dd71163eb24636a1845883489b542f2'
TARGET='model.language_model.layers.33.mlp.down_proj'
FILES={'train.jsonl':'f83ee8de53c6c9afd34f37d495367a3d77039a4e25e5c6d6507265f9d20a8d09','eval.jsonl':'9727420e0aca06ad8e0828f342e2bd4b3a2e9ae7ff19fcc254b8573cc9d9ecdf'}
def digest(x):return hashlib.sha256(x).hexdigest()
def write(path,b):
 path=Path(path)
 path.parent.mkdir(parents=True,exist_ok=True)
 if os.getenv('FIDE_LOCAL_PUBLICATION')=='1':
  from fide_training.publication import publish_new
  publish_new(path,b)
 else:
  with path.open('xb') as f:f.write(b)
def load_rows(data,split):
 name='train.jsonl' if split=='train' else 'eval.jsonl'
 f=Path(data)/name
 if not f.exists():
  from huggingface_hub import hf_hub_download
  f=Path(hf_hub_download(data,filename=name,repo_type='dataset',token=False))
 raw=f.read_bytes()
 if digest(raw)!=FILES[name]:raise ValueError('dataset hash mismatch')
 return [z for z in map(json.loads,raw.splitlines()) if z.get('split','train')==split]
def render(z):
 return "[SYSTEM_PROMPT]Route the user's request to one service. Reply with only one letter. "+', '.join(c+' = '+s for c,s in zip('TRC',z['names']))+'.[/SYSTEM_PROMPT][INST]'+z['text']+'[/INST]'
def backbone(root,dev):
 kw={} if Path(root).is_dir() else dict(revision=REV,token=False)
 tok=AutoTokenizer.from_pretrained(root,fix_mistral_regex=True,**kw)
 ids=[tok.encode(a,add_special_tokens=False) for a in 'TRC']
 assert ids==[[1084],[1082],[1067]]
 model=AutoModelForImageTextToText.from_pretrained(root,dtype=torch.bfloat16,attn_implementation='sdpa',**kw)
 model.to(dev).eval()
 assert model.get_submodule(TARGET).weight.shape==(4096,14336)
 return tok,model,[x[0] for x in ids]
def batches(tok,rows,dev,size):
 seq=[tok.encode(render(z)) for z in rows]
 assert all(x[0]==1 and x[-1]==4 and len(x)<160 for x in seq)
 for lo in range(0,len(rows),size):
  part=seq[lo:lo+size];width=max(map(len,part))
  mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x in part],device=dev)
  ids=torch.tensor([x+[0]*(width-len(x)) for x in part],device=dev)
  yield lo,dict(input_ids=ids,attention_mask=mask,use_cache=False),mask.sum(1)-1
@torch.no_grad()
def capture(tok,m,choices,rows,dev,bs):
 buf={};saved=[]
 def grab(key):
  def hook(_,args):buf[key]=args[0][indices,last].detach().float().cpu()
  return hook
 hooks=[m.get_submodule(TARGET).register_forward_pre_hook(grab('x')),m.model.language_model.norm.register_forward_pre_hook(grab('h'))]
 for lo,args,last in batches(tok,rows,dev,bs):
  indices=torch.arange(len(last),device=dev)
  h=m.model.language_model(**args).last_hidden_state[indices,last]
  logits=m.lm_head(h).float().cpu()
  saved.append({**buf,'native':logits[:,choices].contiguous(),'free':logits.argmax(1)})
  if lo%(bs*8)==0:print('cached',lo+len(last),len(rows),flush=True)
 for hook in hooks:hook.remove()
 d={k:torch.cat([z[k] for z in saved],0) for k in saved[0]}
 d.update(g=m.model.language_model.norm.weight.detach().float().cpu(),W=m.lm_head.weight[choices].detach().float().cpu())
 assert all(torch.isfinite(v).all() for v in d.values())
 return d
def options():
 p=argparse.ArgumentParser()
 p.add_argument('--base',default=BASE)
 p.add_argument('--data',required=True)
 p.add_argument('--device',choices=['mps','cuda','cpu'],default='cuda')
 p.add_argument('--bs',type=int,default=16)
 p.add_argument('--out',type=Path,required=True)
 return p
if __name__=='__main__':
 p=options();p.add_argument('--dev',action='store_true');a=p.parse_args()
 start=time.time()
 t,m,choices=backbone(a.base,a.device)
 for split in ['train']+(['dev'] if a.dev else []):
  rows=load_rows(a.data,split)
  d=capture(t,m,choices,rows,a.device,a.bs)
  write(a.out/(split+'.safetensors'),save(d,metadata={'source':REV,'split':split,'rows':digest(json.dumps(rows,sort_keys=True).encode())}))
  print(split,'seconds',round(time.time()-start,2),flush=True)
