"""Recalculate performance and MACA activity statistics from retained raw evidence."""
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from perf_token_timing import audit_record, boundary

def read(path): return json.loads(Path(path).read_text())
def lines(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x]
def percentile(values,p):
    xs=sorted(values)
    if not xs or any(not math.isfinite(x) for x in xs):raise ValueError('finite samples required')
    i=(len(xs)-1)*p/100;lo=int(i);hi=min(lo+1,len(xs)-1)
    return xs[lo]+(xs[hi]-xs[lo])*(i-lo)

def timing_summary(folders):
    rows=[];rounds=[];segments=[];metadata=[]
    for folder in map(Path,folders):
        assert read(folder/'completed.json')['normal_scope_return']
        m=read(folder/'metadata.json');assert not m['collector'] and m['output_equal_original']
        metadata.append(m)
        rec=lines(folder/'requests.jsonl')
        assert len(rec)==5 and [r['request_kind'] for r in rec]==['warmup']*2+['measured']*3
        for i,r in enumerate(rec):
            assert r['request']==i
            audit_record(r['token_clock'])
        measured=[r['token_clock']['metrics'] for r in rec[2:]]
        rows.extend(measured)
        rounds.append({k:statistics.median(r[k] for r in measured) for k in ('ttft_ms','tpot_ms','cpu_service_ms')})
        segments.extend(r for r in read(folder/'segments.json') if r['kind']=='measured')
    shape_keys=('model','dtype','batch','input_length','output_length','capacity','tp','pp','graph','physical_gpu','pci')
    assert all({k:m[k] for k in shape_keys}=={k:metadata[0][k] for k in shape_keys} for m in metadata)
    seconds=sum(r['cpu_service_ms'] for r in rows)/1000
    generated=sum(r['generated_tokens'] for r in rows)
    result=dict(samples=len(rows),processes=len(folders),rounds=rounds,boundary=boundary(),
        configuration={k:metadata[0][k] for k in shape_keys},warmup_per_process=2,measured_per_process=3,
        output_tokens_per_s=generated/seconds,batch_requests_per_s=len(rows)/seconds,
        sequences_per_s=len(rows)*metadata[0]['batch']/seconds,generated_tokens=generated,
        measured_service_seconds=seconds,
        load_seconds_median=statistics.median(m['load_seconds'] for m in metadata),
        cache_reset_ms=statistics.median(r['cache_reset_ms'] for r in segments),
        first_forward_host_ms=statistics.median(r['first_forward_host_ms'] for r in segments),
        percentile_method='linear interpolation over 9 measured batch requests; small-sample diagnostic',
        output_equal_original=True)
    for key in ('ttft_ms','tpot_ms','cpu_service_ms'):
        # Same process-balanced medians as the qualified performance chat.
        result[key]=statistics.median(r[key] for r in rounds)
        result[key+'_p50']=percentile([r[key] for r in rows],50)
        result[key+'_p95']=percentile([r[key] for r in rows],95)
    result['inter_token_ms']=[statistics.median(r['inter_token_ms'][i] for r in rows) for i in range(metadata[0]['output_length']-1)]
    return result

def compare(before,after):
    assert before['configuration']==after['configuration'],'same model, precision, workload and GPU required'
    assert before['samples']==after['samples'] and before['processes']==after['processes']
    assert before['boundary']==after['boundary'] and before['output_equal_original'] and after['output_equal_original']
    changes={k:(before[k]-after[k])*100/before[k] for k in ('ttft_ms','tpot_ms','cpu_service_ms')}
    changes['output_tokens_per_s']=(after['output_tokens_per_s']/before['output_tokens_per_s']-1)*100
    return dict(baseline=before,optimized=after,improvement_percent=changes,
        same_workload=True,output_equal_original=True,adoption='same original generated token rows; performance direction is reported as measured',
        claim_scope='B16/2048/16 BF16 TP1 PP1, three paired alternating process rounds')

def union_ns(intervals):
    total=0;left=right=None
    for a,b in sorted(intervals):
        if left is None:left,right=a,b
        elif a<=right:right=max(right,b)
        else:total+=right-left;left,right=a,b
    return total+(right-left if left is not None else 0)

def family(name):
    n=name.lower()
    for text,label in [('causalsoftmax','CausalSoftmax'),('gemm','GEMM/GEMV'),('gemv','GEMM/GEMV'),('rope','RoPE'),
                       ('swiglu','SwiGLU'),('rmsnorm','Add/RMSNorm'),('rearrange','Rearrange')]:
        if text in n:return label
    return 'Other'

def trace_summary(folder):
    folder=Path(folder);rows=lines(folder/'activity.jsonl');phases=read(folder/'phases.json')
    summary=rows[-1];assert summary['kind']=='summary' and summary['records']==len(rows)-1
    assert summary['errors']==summary['dropped']==summary['buffers']==0,'incomplete MACA activity capture'
    assert len(phases)==1;phase=phases[0]
    data=rows[:-1];kernels=[r for r in data if r['kind']=='kernel'];copies=[r for r in data if r['kind']=='memcpy']
    apis=[r for r in data if r['kind']=='runtime']
    assert kernels and all(r['return']==0 for r in apis)
    assert all(type(r[k]) is int for r in data for k in ('start_ns','end_ns'))
    assert all(0<r['start_ns']<=r['end_ns'] for r in data)
    assert all(phase['start_ns']<=r['start_ns']<=r['end_ns']<=phase['end_ns'] for r in kernels+copies)
    groups=defaultdict(lambda:dict(count=0,duration_ms=0.0));names=defaultdict(lambda:dict(count=0,duration_ms=0.0))
    for r in kernels:
        for g in (groups[family(r['name'])],names[r['name']]):
            g['count']+=1;g['duration_ms']+=(r['end_ns']-r['start_ns'])/1e6
    total=sum(g['duration_ms'] for g in groups.values())
    family_rows=sorted([dict(name=k,**v,share_pct=v['duration_ms']*100/total) for k,v in groups.items()],key=lambda x:-x['duration_ms'])
    slots=[];gs=sorted([r for r in kernels if family(r['name'])=='GEMM/GEMV'],key=lambda x:x['start_ns'])
    ss=sorted([r for r in kernels if family(r['name'])=='CausalSoftmax'],key=lambda x:x['start_ns'])
    if len(gs)==169 and len(ss)==28 and all(gs[i*6+1]['end_ns']<=ss[i]['start_ns']<=ss[i]['end_ns']<=gs[i*6+2]['start_ns'] for i in range(28)):
        for j,label in enumerate(('QKV','QK','AV','O','GateUp','Down')):
            ms=sum(gs[i*6+j]['end_ns']-gs[i*6+j]['start_ns'] for i in range(28))/1e6
            slots.append(dict(name=label,count=28,duration_ms=ms,share_pct=ms*100/total))
        r=gs[-1];ms=(r['end_ns']-r['start_ns'])/1e6
        slots.append(dict(name='LM head',count=1,duration_ms=ms,share_pct=ms*100/total))
    top=family_rows[0]
    return dict(phase='Prefill' if phase['step']==0 else 'Decode',logical_kv=phase['logical_kv'],
        capture_wall_ms=(phase['end_ns']-phase['start_ns'])/1e6,kernel_sum_ms=total,
        gpu_activity_union_ms=union_ns([(r['start_ns'],r['end_ns']) for r in kernels+copies])/1e6,
        copy_ms=sum(r['end_ns']-r['start_ns'] for r in copies)/1e6,copy_bytes=sum(r['bytes'] for r in copies),
        kernels=len(kernels),runtime_calls=len(apis),copies=len(copies),families=family_rows,source_slots=slots,
        top_kernels=sorted([dict(name=k,**v) for k,v in names.items()],key=lambda x:-x['duration_ms'])[:15],
        dropped=0,errors=0,bottleneck=f"{top['name']}占核函数累计时间{top['share_pct']:.2f}%，优先复核该路径。",
        scope='MACA activity 单次选定Forward采样；核函数累计时间可能重叠，GPU并集为去重活动时间。采样耗时单列，不参与正式提速计算。')
