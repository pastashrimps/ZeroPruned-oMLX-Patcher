"""Data-only validator for Mistral Large 5 compact v3. No MLX or release catalog needed."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import stat

VERSION = 'flash-mxfp4-p64-v3'
INDEX = 'model.safetensors.index.json'
DRAFT = 'language_model.mtp.layers.0.mlp.switch_mlp.'
AUXILIARY = {'NOTICE','LICENSE','LICENSE.md','README.md','tekken.json','.DS_Store','SHA256SUMS'}
SIDECARS = {'config.json', INDEX, 'tokenizer.json', 'tokenizer_config.json', 'processor_config.json',
            'preprocessor_config.json','special_tokens_map.json'}
WIDTH = {'U8':1,'BF16':2,'F16':2,'U32':4,'F32':4}


def require(value, reason):
    if not value:
        raise ValueError('Flash v3: ' + reason)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def loads(data):
    def invalid(_):
        raise ValueError('Non-finite JSON number')
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=invalid)


def regular(file):
    st = file.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, 'expected a regular, unlinked file')
    return st


def document(file, limit=4<<20):
    require(0 < regular(file).st_size <= limit, 'invalid document size')
    value = loads(file.read_bytes())
    require(isinstance(value,dict), 'expected a JSON object')
    return value


def safe_config(value):
    if isinstance(value, dict):
        for key, item in value.items():
            require(key not in ('auto_map','model_file','custom_pipelines','tokenizer_file',
                                'tokenizer_files','vocab_file','merges_file','configuration_files')
                    and (key!='trust_remote_code' or item is False), 'model-supplied code or paths are unsupported')
            safe_config(item)
    elif isinstance(value,list):
        for item in value:
            safe_config(item)
    elif isinstance(value,float):
        require(math.isfinite(value), 'non-finite setting')


def _shape_table(rows):
    return {pattern.replace('#',str(i)):value for pattern,value,indices in rows for i in indices}


@lru_cache(maxsize=3)
def schema(layout):
    data = document(Path(__file__).with_name(layout+'.json'))
    for field in ('tensors','quantization'):
        data[field] = _shape_table(data[field])
    return data


def same(value, expected):
    return json.dumps(value,sort_keys=True,allow_nan=False)==json.dumps(expected,sort_keys=True,allow_nan=False)


def architecture(config):
    safe_config(config)
    require(config.get('compact_format') == VERSION, 'unsupported compact format')
    layout = config.get('compact_layout')
    require(layout in ('xylo','oq4e') and config.get('trust_remote_code') is False, 'unsupported layout or trust setting')
    q = config.get('quantization')
    require(isinstance(q,dict) and same(q,config.get('quantization_config',q)), 'inconsistent quantization')
    if layout == 'xylo':
        layout += '-bf16' if q.get('language_model.lm_head') is False else '-8'
    spec = schema(layout)
    image=config.get('image_token_index')
    require(type(image) is int and image==spec['geometry']['image_token_index'],
            'incompatible image token index')
    alias=config.get('image_token_id',image)
    require(type(alias) is int and alias==image, 'contradictory image token ID')
    require(same(q,spec['quantization']), 'incompatible quantization geometry')
    for key,expect in spec['geometry'].items():
        require(same(config.get(key),expect), 'unsupported architecture field '+key)
    text = config.get('text_config')
    require(isinstance(text,dict), 'missing language model')
    for key,expect in spec['text'].items():
        require(same(text.get(key),expect),'unsupported text field '+key)
    limit = text.get('max_position_embeddings')
    require(type(limit) is int and 2048 <= limit <= 1048576, 'invalid context bound')
    for key,expect in dict(v_head_dim=256,use_load_balancing_bias=True,eos_token_id=2,bos_token_id=1,
                           linear_attention_type='gdp').items():
        require(same(text.get(key,expect),expect),'unsupported text field '+key)
    return spec


def _tokenizer_document(file,limit=4<<20):
    try:
        return document(file,limit)
    except (ValueError,RecursionError) as exc:
        raise ValueError('Flash v3: invalid tokenizer document') from exc


def _tokenizer_mappings(tokenizer,options,spec):
    """Bounded data-only validation, repeated before constructing the tokenizer."""
    model=tokenizer.get('model')
    require(isinstance(model,dict) and isinstance(model.get('vocab'),dict),'missing tokenizer vocabulary')
    vocab=model['vocab']
    image=vocab.get('[IMG]')
    require(type(image) is int and image==spec['geometry']['image_token_index'],
            'tokenizer [IMG] contradicts image token index')
    require(model.get('type')=='BPE' and len(vocab)==262144 and
            all(type(i) is int and 0<=i<len(vocab) for i in vocab.values())
            and len(set(vocab.values()))==len(vocab),'unsupported tokenizer vocabulary')
    for token,idx in {'<unk>':0,'<s>':1,'</s>':2,'[IMG]':10,'[IMG_BREAK]':12,'[IMG_END]':13}.items():
        require(vocab.get(token)==idx,'incorrect tokenizer IDs')
    added=tokenizer.get('added_tokens',[])
    decoder=options.get('added_tokens_decoder',{})
    require(isinstance(added,list) and isinstance(decoder,dict) and len(added)==len(decoder)<=len(vocab),
            'inconsistent tokenizer mappings')
    seen=set()
    for entry in added:
        require(isinstance(entry,dict),'invalid tokenizer entry')
        idx,content=entry.get('id'),entry.get('content')
        require(type(idx) is int and idx not in seen and isinstance(content,str) and vocab.get(content)==idx,
                'inconsistent tokenizer added token')
        seen.add(idx)
        # Equal cardinality and unique IDs mean this also rules out orphan
        # decoder entries, aliases for a decimal key and duplicate content.
        reverse=decoder.get(str(idx))
        require(isinstance(reverse,dict) and reverse.get('content')==content
                and ('id' not in reverse or (type(reverse['id']) is int and reverse['id']==idx)),
                'inconsistent tokenizer decoder')


def processor(path,spec,*,deep=True):
    from .template import CHAT_TEMPLATE
    for name, fields in spec['processor'].items():
        actual=document(path/name)
        require(same(actual,fields), 'incompatible '+name)
    template = path/'chat_template.jinja'
    if template.exists():
        require(regular(template).st_size < 65536 and template.read_text()==CHAT_TEMPLATE,
                'unsupported template. Use the application template')
    options = _tokenizer_document(path/'tokenizer_config.json')
    safe_config(options)
    require(options.get('tokenizer_class')=='PreTrainedTokenizerFast' and
            options.get('chat_template',CHAT_TEMPLATE)==CHAT_TEMPLATE,'unsupported tokenizer or template')
    for name,value in spec['processor']['special_tokens_map.json'].items():
        require(options.get(name)==value,'inconsistent special tokens')
    tokenizer = _tokenizer_document(path/'tokenizer.json',128<<20)
    _tokenizer_mappings(tokenizer,options,spec)
    if not deep:
        return
    from tokenizers import Tokenizer
    Tokenizer.from_file(str(path/'tokenizer.json'))


def listing(path):
    require(path.resolve()==path.absolute() and path.is_dir(),'unsafe directory')
    files = {file.name:regular(file) for file in path.iterdir()}
    require(SIDECARS.issubset(files), 'missing processor data or index')
    for name in files:
        require(name in SIDECARS | AUXILIARY | {'chat_template.jinja'} or
                re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._ -]{0,220}\.safetensors',name),
                'unsupported file. Keep scripts and extra data outside the model')
    return files


def discover(path,config,*,deep=False):
    """Small local reads only. Do not open a user's template before this check."""
    files = listing(path)
    require(same(config,document(path/'config.json')), 'configuration changed')
    spec = architecture(config)
    idx = document(path/INDEX,16<<20)
    meta=idx.get('metadata')
    require(isinstance(meta,dict),'invalid index metadata')
    for declarations in (meta,idx):
        for field in ('compact_format','format'):
            require(declarations.get(field,VERSION)==VERSION, 'unsupported index format')
        require(declarations.get('compact_layout',config['compact_layout'])==config['compact_layout'],
                'contradictory index compact layout')
    mapping = idx.get('weight_map')
    require(isinstance(mapping,dict) and set(mapping.values())==
            {name for name in files if name.endswith('.safetensors')}, 'incomplete or unsafe index')
    require(type(meta.get('total_size')) is int and
            meta['total_size']==sum(files[n].st_size for n in set(mapping.values())), 'wrong index totals')
    processor(path,spec,deep=deep)
    return files,spec,idx


def header(path,size,names):
    with path.open('rb') as stream:
        length=int.from_bytes(stream.read(8),'little')
        require(0<length<=min(16<<20,size-8), 'invalid safetensors header length')
        entries=loads(stream.read(length))
    meta=entries.pop('__metadata__',{})
    require(isinstance(meta,dict) and all(isinstance(v,str) for v in meta.values())
            and meta.get('format','mlx')=='mlx' and
            meta.get('compact_format','flash-p64') in ('flash-p64',VERSION,'flash-mxfp4-v1'),'bad shard metadata')
    if meta.get('compact_format')=='flash-mxfp4-v1':
        require(all('.compact.' not in key and not key.endswith('.p64') for key in names),
                'invalid metadata for packed bank')
    require(set(entries)==names, 'shard disagrees with index')
    stop=0
    for key,state in sorted(entries.items(),key=lambda item:item[1]['data_offsets']):
        require(set(state)=={'shape','dtype','data_offsets'}, 'unknown tensor field')
        shape,dtype=state['shape'],state['dtype']
        lo,hi=state['data_offsets']
        require(dtype in WIDTH and isinstance(shape,list) and 1<=len(shape)<=6 and
                all(type(n) is int and 0<n<=2**32 for n in shape), 'invalid dimensions')
        require(type(lo) is type(hi) is int and lo==stop and hi-lo==WIDTH[dtype]*math.prod(shape)
                and 8+length+hi<=size, 'invalid tensor range')
        stop=hi
        yield key,[dtype,shape],(path,8+length+lo,hi-lo)
    require(8+length+stop==size, 'untracked shard data')


def inspect(path,config,*,scales=True,cancel=lambda:None):
    files,spec,idx = discover(path,config,deep=True)
    grouped=defaultdict(set)
    for key,name in idx['weight_map'].items():
        grouped[name].add(key)
    shapes,locations={},{}
    for name,keys in grouped.items():
        cancel()
        for key,shape,where in header(path/name,files[name].st_size,keys):
            shapes[key],locations[key]=shape,where
    expected=spec['tensors'].copy()
    streams={DRAFT+'w1.p64':176160768,DRAFT+'w2.p64':176160768}
    for idx,ffn in enumerate(spec['text']['ffn_layer_types']):
        if ffn!='moe':
            continue
        base=f'language_model.model.layers.{idx}.mlp.compact.'
        key=base+'live'
        expected[key]=['U8',[512,896]]
        require(shapes.get(key)==expected[key], 'invalid channel bitmap')
        p,offset,size=locations[key]
        with p.open('rb') as src:
            src.seek(offset)
            mask=src.read(size)
        counts=[int.from_bytes(mask[i:i+896],'little').bit_count() for i in range(0,size,896)]
        require(len(mask)==size and min(counts)>0, 'empty or truncated expert')
        rows=sum((n+7)&~7 for n in counts)
        expected[base+'up']=['U32',[rows,192]]
        expected[base+'down']=['U32',[rows*192]]
        streams[base+'s1_p64']=rows*48
        streams[base+'s2_p64']=176160768
    for key,length in streams.items():
        require(key in shapes, 'missing packed scale stream')
        words=shapes[key][1][0]
        blocks=length//64
        require(blocks*5<=words<=blocks*17,'invalid P64 length')
        expected[key]=['U32',[words]]
    require(shapes==expected, 'tensor name, dtype or shape mismatch')
    if scales:
        import numpy as np
        from omlx.patches.mistral_large5.p64.exponents import validate
        for key,length in streams.items():
            cancel()
            p,offset,size=locations[key]
            packed=np.memmap(p,mode='r',dtype='<u4',offset=offset,shape=(size//4,))
            validate(packed,length)
            del packed
    return grouped
