"""Isolated matching vLLM kernels; NOT a substitute for serving validation.

Graph replay removes host launch gaps when identifying kernel coefficients.
Eager timings are retained as a separate observable. Uses one layer's weights.
"""
import argparse
import json
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from vllm.v1.attention.backends.flash_attn import reshape_and_cache_flash
from vllm.vllm_flash_attn import flash_attn_varlen_func


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lengths',default='512,600,800,1024,1200,1600,2000,2500,3000,544,704,896,1400,2200,2800')
    p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--output',default='outputs/kernel-components-20261103/raw.json')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261103)
    d,ff,heads,kvheads,hd=3584,18944,28,4,128
    dtype=torch.bfloat16
    device='cuda'
    def tensor(*shape):
        return torch.randn(shape,device=device,dtype=dtype)*.01
    wq=tensor(d+2*kvheads*hd,d)
    wo=tensor(d,d)
    wg=tensor(2*ff,d)
    wd=tensor(d,ff)
    bias=torch.zeros(d+2*kvheads*hd,device=device,dtype=dtype)
    scale=torch.ones((),device=device)
    rows=[]

    def measure(fn,label):
        for _ in range(8): fn()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        for _ in range(8): graph.replay()
        torch.cuda.synchronize()
        results={}
        for mode,run in [('graph',graph.replay),('eager',fn)]:
            pairs=[]
            torch.cuda.nvtx.range_push(label+'/'+mode)
            for _ in range(args.repeats):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record(); run(); b.record(); pairs.append((a,b))
            pairs[-1][1].synchronize()
            torch.cuda.nvtx.range_pop()
            results[mode]=[a.elapsed_time(b)/1000 for a,b in pairs]
        del graph
        return results

    lengths=[int(x) for x in args.lengths.split(',')]
    random.Random(20261103).shuffle(lengths)
    with torch.inference_mode():
        for length in lengths:
            x=tensor(length,d)
            def qkv(): return F.linear(x,wq,bias)
            def output(): return F.linear(x,wo)
            def mlp():
                gate=F.linear(x,wg)
                act=torch.empty((length,ff),device=device,dtype=dtype)
                torch.ops._C.silu_and_mul(act,gate)
                return F.linear(act,wd)
            q=tensor(length,heads,hd)
            k=tensor(length,kvheads,hd)
            v=tensor(length,kvheads,hd)
            # Fixed larger backing cache, as in the serving worker.
            cache=torch.zeros((2,256,16,kvheads,hd),device=device,dtype=dtype)
            slots=torch.arange(length,device=device,dtype=torch.int64)
            def write():
                reshape_and_cache_flash(k,v,cache[0],cache[1],slots,'auto',scale,scale)
            for name,fn in [('qkv',qkv),('o_projection',output),('mlp',mlp),('kv_write',write)]:
                rows.append(dict(L=length,H=0,scope=name,**measure(fn,f'{length}/0/{name}')))
            # History sweep separates attention's L*H dependence from L^2.
            for history in (0,256,768):
                if length+history>4096: continue
                slots=torch.arange(history,history+length,device=device,dtype=torch.int64)
                write()
                cu=torch.tensor([0,length],device=device,dtype=torch.int32)
                used=torch.tensor([history+length],device=device,dtype=torch.int32)
                table=torch.arange(256,device=device,dtype=torch.int32).view(1,-1)
                attout=torch.empty_like(q)
                def attention():
                    return flash_attn_varlen_func(q,cache[0],cache[1],length,cu,
                        history+length,seqused_k=used,causal=True,block_table=table,
                        softmax_scale=hd**-.5,out=attout,fa_version=2)
                rows.append(dict(L=length,H=history,scope='attention',
                                 **measure(attention,f'{length}/{history}/attention')))
            print(f'completed L={length}',flush=True)
            del x,q,k,v,cache
            torch.cuda.empty_cache()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(metadata=dict(gpu=torch.cuda.get_device_name(),
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),torch=torch.__version__,
        cuda=torch.version.cuda,d_model=d,d_ff=ff,heads=heads,kv_heads=kvheads,
        attention_version=2,dtype=str(dtype),note='standalone graph/eager kernels, not serving'),
        rows=rows),indent=2))

if __name__=='__main__': main()
