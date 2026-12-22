# SPDX-License-Identifier: Apache-2.0
"""ZeroPruned P64 reader for native oMLX. All code comes from the app."""
from .policy import metadata, stable
import fcntl
import logging
import re
import time
import mlx.core as mx
from mlx.utils import tree_flatten
from ..config import ModelConfig
from ..model import Model
from ..processing import load_processor
from .precision import Affine,BFHead,Unquantized
from .experts import PackedExperts

LOG=logging.getLogger(__name__)
TRUNK='language_model.model.'
MTP='language_model.mtp.'
DRAFT=MTP+'layers.0.mlp.switch_mlp.'
MAP={
 'input_layernorm_weight':'input_layernorm.weight',
 'post_attention_layernorm_weight':'post_attention_layernorm.weight',
 'self_attn.wo':'self_attn.o_proj','self_attn.o_norm_weight':'self_attn.o_norm.weight',
 'self_attn.idx_q_norm_w':'self_attn.indexer.q_input_norm.weight',
 'self_attn.idx_q_norm_b':'self_attn.indexer.q_input_norm.bias',
 'self_attn.idx_k_norm_w':'self_attn.indexer.k_norm.weight',
 'self_attn.idx_k_norm_b':'self_attn.indexer.k_norm.bias',
 'self_attn.idx_wq_b':'self_attn.indexer.wq_b','self_attn.idx_wk':'self_attn.indexer.wk',
 'self_attn.idx_weights_proj':'self_attn.indexer.weights_proj',
 'mlp.shortcut_read_logit':'mlp.shortcut_wide_residual.read_logit',
 'mlp.shortcut_norm_weight':'mlp.shortcut_norm.weight',
 'mlp.gate_weight':'mlp.gate.weight','mlp.routed_norm_weight':'mlp.routed_expert_norm.weight',
 'mlp.down_proj':'mlp.routed_expert_down_proj','mlp.up_proj':'mlp.routed_expert_up_proj',
 'mlp.shared_w1':'mlp.shared_experts.w1','mlp.shared_w2':'mlp.shared_experts.w2',
}
for prefix,name in [('attn','attention'),('ffn','ffn')]:
    for key,value in [('read','read'),('write','write'),('ret','retention')]:
        MAP[prefix+'_'+key+'_logit']=name+'_wide_residual.'+value+'_logit'

def read(path):
    with path.open('rb') as f:
        fcntl.fcntl(f,fcntl.F_NOCACHE,1)
        items=mx.load(f,format='safetensors')
        mx.eval(items)
    return items

def join(values,ps,dest,names,fields):
    for suffix in fields:
        parts=[values.pop(ps+item+suffix) for item in names]
        if len({(a.dtype,a.shape[1:]) for a in parts})!=1:raise ValueError('Incompatible projection rows')
        a=mx.concatenate(parts,axis=0,stream=mx.cpu)
        if dest=='conv1d.weight':a=a[...,None]
        mx.eval(a)
        values[ps+dest+suffix]=a

def remap(text,cfg):
    for i,spec in enumerate(cfg.text_config.layer_specs()):
        ps=TRUNK+f'layers.{i}.self_attn.'
        if ps+'wq.weight' not in text:continue
        if spec.is_linear_attention:
            join(text,ps,'wqkv_gate',['wq','wk','wv','wo_gate'],['.weight','.scales','.biases'])
            join(text,ps,'conv1d.weight',['q_conv1d_weight','k_conv1d_weight','v_conv1d_weight'],[''])
            join(text,ps,'w_decay_beta',['w_decay','w_beta'],['.weight'])
        else:join(text,ps,'qkv_proj',['wq','wk','wv'],['.weight','.scales','.biases'])
    result={}
    for key,value in text.items():
        match=re.match(r'^(language_model\.model\.layers\.\d+\.)(.*)$',key)
        if match:
            ps,tail=match.groups()
            orig,_,field=tail.rpartition('.')
            if tail in MAP:tail=MAP[tail]
            elif orig in MAP:tail=MAP[orig]+'.'+field
            if tail=='mlp.gate.weight':
                value=value.astype(mx.float32,stream=mx.cpu);mx.eval(value)
            key=ps+tail
        if key=='language_model.norm_weight':key=TRUNK+'norm.weight'
        if key=='language_model.wide_readout_logit':key=TRUNK+'wide_residual_readout.read_logit'
        if key in result:raise ValueError('Duplicate Flash parameter '+key)
        result[key]=value
    return result

def install(root,name,layer):
    path=name.split('.')
    m=root
    for s in path[:-1]:m=m[int(s)] if s.isdigit() else getattr(m,s)
    setattr(m,path[-1],layer)

def module_weights(model,tensors):
    native=dict(tree_flatten(model.parameters()))
    for key,s in list(tensors.items()):
        if not key.endswith('.scales'):continue
        name=key[:-7]
        w=tensors[name+'.weight']
        bias=tensors[name+'.biases']
        if name+'.weight' not in native or native[name+'.weight'].shape!=(w.shape[0],w.shape[1]*4):
            raise ValueError('Incompatible native shape '+name)
        install(model,name,Affine(w,s,bias,embed=name.endswith('embed_tokens')))
    for key,w in tensors.items():
        if key.endswith('.w_decay_beta.weight'):
            if native[key].shape!=w.shape:raise ValueError('Wrong GDP gates')
            install(model,key[:-7],Unquantized(w))
    if 'language_model.lm_head.weight' in tensors and 'language_model.lm_head.scales' not in tensors:
        model.language_model.lm_head=BFHead(tensors['language_model.lm_head.weight'])
    for layer in model.language_model.layers:
        layer.self_attn._flash_p64=True
        if not layer.is_linear_attention and layer.self_attn.indexer is not None:
            layer.self_attn.indexer._flash_p64=True
        if layer.spec.is_moe:layer.mlp.shared_experts._flash_p64=True
        elif layer.spec.has_ffn:layer.mlp._flash_p64=True

def bank_for(data,idx=None):
    if idx is None:
        return PackedExperts(*(data[DRAFT+k] for k in ('w1.weight','w2.weight','w1.p64','w2.p64')))
    key=TRUNK+f'layers.{idx}.mlp.compact.'
    return PackedExperts(*(data[key+k] for k in ('up','down','s1_p64','s2_p64','live')))

def read_flash(path,raw,enabled,depth,fixed,*,load_vision=True):
    start=time.monotonic()
    from .format import inspect
    label, stamps = metadata(path, raw)
    files = inspect(path, raw)
    stable(path, stamps)
    LOG.info("ZeroPruned P64 v3 %s validated. Vision=%s, native MTP=%s", label, load_vision, enabled)
    cfg=ModelConfig.from_dict(raw)
    if not load_vision:
        cfg.vision_config=None
    native=raw.get('compact_layout')=='oq4e'
    if (cfg.text_config.num_hidden_layers,cfg.text_config.moe_latent_size,cfg.text_config.num_experts_per_tok)!=(52,1536,10):
        raise ValueError('Unsupported model geometry')
    cfg.text_config._flash_p64=True
    model=Model(cfg);lm=model.language_model
    if enabled:
        lm.attach_mtp()
        # The draft indexer also sees the entire history when priming.
        for stage in lm.mtp.layers:
            if stage.self_attn.indexer is not None:
                stage.self_attn.indexer._flash_p64=True
            stage.self_attn._flash_bound_gather=True
    values={};banks=[];n_experts=0
    LOG.info("Flash compact loader starting. MTP=%s, adaptive=%s, depth=%s", enabled,not fixed,depth)
    def components(predicate):
        # Shard names and placement are not part of the release-independent format.
        selected={}
        for file, names in sorted(files.items()):
            wanted={k for k in names if predicate(k)}
            if not wanted:
                continue
            if wanted==names:
                data=read(path/file)
            else:
                # MLX defers a file-path safetensors read until evaluation. Keep
                # only this component when a custom shard holds multiple banks.
                data=mx.load(str(path/file),format='safetensors')
            if set(data)!=names:
                raise ValueError('Shard disagrees with index: '+file)
            selected.update({k:v for k,v in data.items() if k in wanted})
            del data
        mx.eval(selected)
        return selected
    values=components(lambda k: '.compact.' not in k and not k.startswith(DRAFT)
                      and (enabled or not k.startswith(MTP))
                      and (cfg.vision_config is not None or not k.startswith(('vision_tower.','multi_modal_projector.'))))
    if native:
        from ..loading import _quantize_model_for_weights
        values=model.sanitize(values)
        _quantize_model_for_weights(model,values,cfg)
        # Keep oQ4e's original affine projections and recurrence. Bound the
        # long-context index search and complete sparse gathers in small groups.
        for layer in lm.layers:
            if not layer.is_linear_attention:
                layer.self_attn._flash_bound_gather=True
                if layer.self_attn.indexer is not None:
                    layer.self_attn.indexer._flash_p64=True
    else:
        values=remap(values,cfg)
        module_weights(model,values)
    def attach(name,bank):
        install(model,name,bank)
        for k,w in tree_flatten(bank.parameters()):values[name+'.'+k]=w
        banks.append(bank)
    for i,layer in enumerate(lm.layers):
        if layer.spec.is_moe:
            prefix=TRUNK+f'layers.{i}.mlp.compact.'
            bank=bank_for(components(lambda key:key.startswith(prefix)),i)
            if native:
                bank.p64_target=False
                bank.native_oq=True
            attach(TRUNK+f'layers.{i}.mlp.switch_mlp',bank)
            n_experts+=1
            if n_experts%9==0:LOG.info('Flash expert banks %d/36 (%.2f GB active)',n_experts,mx.get_active_memory()/1e9)
    if len(banks)!=36:
        raise ValueError('Incomplete compact expert coverage')
    if enabled:
        draft=bank_for(components(lambda k:k.startswith(DRAFT)))
        draft.native_oq=native
        attach(DRAFT.rstrip('.'),draft)
    model.load_weights(list(values.items()),strict=True)
    del values
    mx.eval(model.parameters());model.eval()
    mx.synchronize();mx.clear_cache()
    lm.configure_mtp(enabled,depth,depth_fixed=fixed)
    if enabled and lm.get_mtp_module() is None:raise ValueError('Missing draft module')
    processor=load_processor(path,trust_remote_code=False)
    LOG.info('Flash loaded in %.1fs. %d packed banks, %d scale bytes, MLX %.2f GB, MTP depth %d (%s)',
             time.monotonic()-start,len(banks),sum(b.exponent_bytes for b in banks),mx.get_active_memory()/1e9,
             lm._omlx_mtp_depth if enabled else 0,'fixed' if fixed else 'adaptive')
    if not processor.tokenizer.chat_template:
        from .template import CHAT_TEMPLATE
        processor.tokenizer.chat_template = processor.chat_template = CHAT_TEMPLATE
    stable(path, stamps)
    LOG.info("ZeroPruned P64 ready: %s, banks=%s, vision=%s, native MTP depth=%s",
             label, len(banks), bool(cfg.vision_config), lm._omlx_mtp_depth if enabled else 0)
    return model,processor
