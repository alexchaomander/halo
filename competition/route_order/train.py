"""Halo offline GRPO on a frozen prefix. Prompts index exact terminal activations."""
import argparse,gc,math,time,os,json,hashlib
from pathlib import Path
import torch,pyarrow
from datasets import Dataset
from tokenizers import Tokenizer,models,pre_tokenizers
from safetensors import safe_open
from safetensors.torch import save,load_file
from transformers import PreTrainedModel,PreTrainedTokenizerFast,PretrainedConfig,set_seed
from transformers.modeling_outputs import CausalLMOutput
from peft import LoraConfig
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.distributed.parallelism_config import ParallelismConfig
from native import BASE,REV,TARGET,load_rows,write,digest
torch.set_num_threads(2)
def table(path,rows,split,device):
 with safe_open(path,framework='pt') as f:meta=f.metadata()
 assert meta==dict(source=REV,split=split,rows=digest(json.dumps(rows,sort_keys=True).encode()))
 return {k:v.to(device) for k,v in load_file(path).items()}
def tokenizer(n):
 vocab={s:i for i,s in enumerate(['<pad>','<bos>','<eos>','<unk>','T','R','C']+['row'+str(i) for i in range(n)])}
 tok=Tokenizer(models.WordLevel(vocab,unk_token='<unk>'))
 tok.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
 return PreTrainedTokenizerFast(tokenizer_object=tok,pad_token='<pad>',bos_token='<bos>',eos_token='<eos>',unk_token='<unk>',padding_side='left')
class RouteHead(torch.nn.Module):
 """Four reserved tokens and the frozen T, R, C projection from Ministral."""
 def __init__(self,W):
  super().__init__()
  assert tuple(W.shape)==(3,4096)
  self.weight=torch.nn.Parameter(torch.nn.functional.pad(W,(0,0,4,0)),requires_grad=False)
 def forward(self,h):
  return torch.nn.functional.pad(h@self.weight[4:].T,(4,0),value=-1e6)
class LastLayer(PreTrainedModel):
 config_class=PretrainedConfig
 def __init__(self,d):
  super().__init__(PretrainedConfig(vocab_size=7,hidden_size=4096,num_hidden_layers=1,pad_token_id=0,bos_token_id=1,eos_token_id=2,use_cache=False,attn_implementation='eager'))
  self.cache=d
  self.A=torch.nn.Parameter(torch.empty(8,14336))
  torch.nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
  self.B=torch.nn.Parameter(torch.zeros(4096,8))
  self.head=RouteHead(d['W'])
 def get_output_embeddings(self):return self.head
 def project(self,d,ids):
  # No attention follows layer 33. The final hidden state contains the
  # unadapted residual, so only this token contributes to the logit delta.
  h=d['h'][ids]+2*((d['x'][ids]@self.A.T)@self.B.T)
  return self.head(h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-5)*d['g'])
 def forward(self,input_ids,attention_mask=None,logits_to_keep=2,**kw):
  assert input_ids.shape[1]==2 and logits_to_keep==2
  z=self.project(self.cache,input_ids[:,0]-7)
  return CausalLMOutput(logits=torch.stack((z,z.detach()),dim=1))
def export(model,out):
 config=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=[TARGET],inference_mode=True,task_type='CAUSAL_LM',base_model_name_or_path=BASE,revision=REV)
 spec=config.to_dict()
 spec['target_modules']=[TARGET]
 # Export only portable adapter fields. PEFT defaults cover unused variants.
 spec={k:spec[k] for k in ['peft_type','task_type','r','lora_alpha','lora_dropout','bias','inference_mode','target_modules','base_model_name_or_path','revision']}
 state={'base_model.model.'+TARGET+'.lora_'+k+'.weight':getattr(model,k).detach().cpu().contiguous() for k in 'AB'}
 write(out/'adapter_config.json',json.dumps(spec,indent=2).encode())
 blob=save(state,metadata={'format':'pt'})
 write(out/'adapter_model.safetensors',blob)
 return digest(blob)
def run(args,train,cache,val,seed,lr,epochs,arm,out):
 set_seed(seed)
 model=LastLayer(cache)
 tok=tokenizer(len(train))
 records=[dict(prompt='row'+str(i),completions=list('TRC'),rewards=list(map(float,row[arm]))) for i,row in enumerate(train)]
 data=Dataset(pyarrow.Table.from_pylist(records),fingerprint=digest(json.dumps(records,sort_keys=True).encode())[:30])
 cfg=OfflineGRPOConfig(output_dir=str(out/'temp'),use_cpu=args.device=='cpu',report_to='none',optim='adamw_torch',save_strategy='no',eval_strategy='no',num_train_epochs=epochs,learning_rate=lr,lr_scheduler_type='constant',per_device_train_batch_size=24,gradient_accumulation_steps=1,logging_strategy='no',seed=seed,data_seed=seed,bf16=False,fp16=False,advantage_method='z_norm',best_completion_emphasis=0.,min_log_prob=-8.,max_prompt_length=96,max_completion_length=1,disable_tqdm=True,dataloader_pin_memory=False,remove_unused_columns=False,dataset_num_proc=1,loss_type='dapo',policy_gradient_formulation='reinforce',kl_beta=0.,drop_degenerate_groups=False)
 trainer=OfflineGRPOTrainer(model=model,args=cfg,processing_class=tok,train_dataset=data,parallelism_config=ParallelismConfig(world_size=1,gpus_per_node=1))
 trace=[];step=trainer.training_step
 def wrapped(m,inputs,num_items_in_batch=None):
  trace.append((inputs['prompt_input_ids'].flatten()-7)*3+(inputs['completion_input_ids'].flatten()-4))
  return step(m,inputs,num_items_in_batch)
 trainer.training_step=wrapped
 result=trainer.train()
 ids=torch.cat(trace).cpu().tolist()
 assert sorted(ids)==sorted(list(range(len(train)*3))*epochs)
 assert result.global_step==epochs*len(train)//8 and math.isfinite(result.training_loss)
 info=dict(arm=arm,seed=seed,lr=lr,epochs=epochs,loss=result.training_loss,order=digest(json.dumps(ids).encode()),steps=result.global_step)
 if val:
  with torch.no_grad():
   y=model.project(val[0],slice(None))[:,4:].argmax(-1).cpu()
   info['dev']=int((y==val[1]).sum())
 info['sha256']=export(model,out)
 write(out/'training.json',json.dumps(info,indent=2).encode())
 print('FIT',json.dumps(info),flush=True)
 del trainer,model
 gc.collect()
 return info
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
 p.add_argument('--cache',type=Path,required=True)
 p.add_argument('--data',required=True)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--recipe',type=Path)
 p.add_argument('--seed',type=int,default=2101)
 p.add_argument('--grid',action='store_true')
 p.add_argument('--controls',action='store_true')
 a=p.parse_args()
 rows=load_rows(a.data,'train')
 d=table(a.cache/'train.safetensors',rows,'train',a.device)
 if a.grid:
  dev=load_rows(a.data,'dev')
  val=(table(a.cache/'dev.safetensors',dev,'dev',a.device),torch.tensor([q['answer'] for q in dev]))
  print('BASE_DEV',int((val[0]['native'].argmax(-1).cpu()==val[1]).sum()),len(dev),flush=True)
  done=[]
  for lr in [.0001,.0003,.001]:
   for epochs in [1,2]:
    for seed in [2101,2102,2103]:
     done.append(run(a,rows,d,val,seed,lr,epochs,'robust',a.out/f'{lr}-{epochs}-{seed}'))
  write(a.out/'grid.json',json.dumps(done,indent=2).encode())
 else:
  c=json.loads(a.recipe.read_bytes())
  for arm in (['robust','average','raw'] if a.controls else ['robust']):
   run(a,rows,d,None,a.seed,c['lr'],c['epochs'],arm,a.out/arm if a.controls else a.out)
if __name__=='__main__':main()
