"""Exact invariant condition replay with optional host tensor storage."""
import os
import torch

def cache(model,conditions,noises,extras,cpu_offload=False,max_cpu_bytes=32*1024**3):
 modules=list(getattr(model,'proj_linears',[]))+list(getattr(model,'bbox_tsdf_projections',[]))+list(getattr(model,'condition_mlps',[]))+[b.cross_attn.to_kv for b in model.blocks]
 if os.environ.get('GENRECON_CACHE_CROSS_K','0')=='1':
  from g3r.modules.attention.modules import MultiHeadAttention
  modules += [b.cross_attn.k_rms_norm for b in model.blocks
              if isinstance(b.cross_attn,MultiHeadAttention) and b.cross_attn.qk_rms_norm]
 if hasattr(model,'bbox_tsdf_encoder'):modules.append(model.bbox_tsdf_encoder)
 if hasattr(model,'global_token_blend'):modules.append(model.global_token_blend)
 originals={m:m.forward for m in modules};forward=model.forward;maps={};verified=[0];host_bytes=0
 with torch.autocast('cuda',dtype=torch.bfloat16):
  for cond,noise,extra in zip(conditions,noises,extras):
   outputs={};branch_bytes=0;keep=True
   def remember(mod,inp,out):
    nonlocal branch_bytes,keep
    if not keep:return
    value=out.detach()
    if cpu_offload:
     size=value.numel()*value.element_size()
     if host_bytes+branch_bytes+size>max_cpu_bytes:
      outputs.clear();keep=False;return
     branch_bytes+=size
    outputs[mod]=(value.to('cpu') if cpu_offload else value,value.device)
   hooks=[m.register_forward_hook(remember) for m in modules]
   try:forward(noise,torch.full((noise.shape[0],),750.,device=noise.device),cond,**extra)
   finally:
    for h in hooks:h.remove()
   maps[id(cond)]=outputs if keep else None
   if keep:host_bytes+=branch_bytes
 def cached(x,t,cond,**kw):
  try:
   # Past the host budget, use the original condition projections rather
   # than accumulating unbounded CPU memory. No tensor is quantized.
   for m,(v,device) in (maps[id(cond)] or {}).items():m.forward=lambda *args,_v=v,_device=device,**kwargs:_v.to(_device)
   result=forward(x,t,cond,**kw)
   if os.environ.get('GENRECON_VERIFY_CONDITION_CACHE','0')=='1':
    for m,f in originals.items():m.forward=f
    reference=forward(x,t,cond,**kw)
    actual_values=result.feats if hasattr(result,'feats') else result
    reference_values=reference.feats if hasattr(reference,'feats') else reference
    assert torch.equal(actual_values,reference_values),'Condition caching changes model velocity'
    verified[0]+=1
   return result
  finally:
   for m,f in originals.items():m.forward=f
 model.forward=cached
 def restore():
  model.forward=forward
  for m,f in originals.items():m.forward=f
  if verified[0]:print('[CONDITION CACHE VERIFIED]',verified[0],'model forwards bitwise equal',flush=True)
 restore.verified_calls=lambda:verified[0]
 restore.storage_cpu_bytes=host_bytes
 restore.uncached_branches=sum(v is None for v in maps.values())
 return restore
