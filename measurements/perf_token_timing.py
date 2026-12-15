"""Host-visible token latency protocol. CPU validation is not a GPU result."""
import math
import statistics

PROTOCOL = 'cpu_input_to_each_cpu_token_v1'


def boundary():
    return dict(protocol=PROTOCOL, clock='host_perf_counter',
        start='CPU input token lists ready, before per-request tensor and cache preparation',
        token_ready='one generated token for every batch row available as Python integers',
        stop='last generated tokens on CPU and device synchronized',
        batch_semantics='whole batch token availability; not API concurrency or queue latency',
        includes_input_preparation=True, includes_fresh_cache=True,
        includes_model_load=False, includes_tokenization=False, includes_text_decoding=False,
        includes_queue=False, includes_console_output=False, fixed_length_generation=True,
        native_per_step_readback_added=True, cache_algorithms_equal=False,
        pure_kernel_time=False, old_generation_measurements_reusable=False)


def positive_int(v):
    return type(v) is int and v > 0


def metrics(raw):
    if set(raw) != {'protocol','start','token_ready','stop','batch','output_len','output_token_rows'} or raw['protocol'] != PROTOCOL:
        raise ValueError('Exact token-visible protocol required')
    batch,n=raw['batch'],raw['output_len'];ticks=raw['token_ready'];rows=raw['output_token_rows']
    if not positive_int(batch) or not positive_int(n) or not isinstance(ticks,list) or len(ticks)!=n or not isinstance(rows,list) or len(rows)!=n:
        raise ValueError('Token count or batch differs')
    times=[raw['start'],*ticks,raw['stop']]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in times):
        raise ValueError('Non-finite or missing host timestamp')
    if any(b<=a for a,b in zip(times[:-2],times[1:-1])) or times[-1]<times[-2]:
        raise ValueError('Token timestamps must be ordered and contained')
    if any(not isinstance(r,list) or len(r)!=batch or any(type(t) is not int or t<0 for t in r) for r in rows):
        raise ValueError('Every step must retain every CPU token')
    intervals=[(b-a)*1000 for a,b in zip(ticks,ticks[1:])]
    return dict(ttft_ms=(ticks[0]-raw['start'])*1000,
        tpot_ms=(ticks[-1]-ticks[0])*1000/(n-1) if n>1 else None,
        inter_token_ms=intervals, cpu_service_ms=(raw['stop']-raw['start'])*1000,
        final_sync_tail_ms=(raw['stop']-ticks[-1])*1000,
        decode_steps=n-1, generated_tokens=batch*n)


class TokenClock:
    """Preallocated timestamp slots; retain original CPU rows without GPU calls."""
    def __init__(self,batch,output_len,clock):
        if not positive_int(batch) or not positive_int(output_len):raise ValueError('Positive shape required')
        self.batch,self.output_len,self.clock=batch,output_len,clock
        self.ticks=[None]*output_len;self.rows=[None]*output_len
        self.count=0;self.started=None;self.finished=False

    def start(self):
        if self.started is not None or self.finished:raise ValueError('Request already started')
        self.started=self.clock()

    def ready(self,step,values):
        if self.started is None or self.finished or type(step) is not int or step!=self.count or self.count>=self.output_len:
            raise ValueError('Missing, repeated or out-of-order token callback')
        tick=self.clock()
        self.ticks[step]=tick;self.rows[step]=values;self.count+=1

    def finish(self):
        if self.started is None or self.finished or self.count!=self.output_len:raise ValueError('Incomplete or duplicate request')
        stop=self.clock();self.finished=True
        raw=dict(protocol=PROTOCOL,start=self.started,token_ready=self.ticks,stop=stop,
            batch=self.batch,output_len=self.output_len,output_token_rows=self.rows)
        return dict(raw=raw,metrics=metrics(raw),boundary=boundary())


def audit_record(record):
    if set(record)!={'raw','metrics','boundary'} or record['boundary']!=boundary():raise ValueError('Token timing declaration changed')
    actual=metrics(record['raw'])
    if record['metrics']!=actual:raise ValueError('Token timing differs from raw timestamps')
    return actual


def process_summary(records):
    if len(records)!=5 or [r['request_kind'] for r in records]!=['warmup','warmup','measured','measured','measured'] or [r['request'] for r in records]!=list(range(5)):
        raise ValueError('Two warmups and three measured records required')
    values=[audit_record(r['token_clock']) for r in records]
    shapes={(r['token_clock']['raw']['batch'],r['token_clock']['raw']['output_len']) for r in records}
    if len(shapes)!=1:raise ValueError('Cannot combine different shapes')
    return dict(boundary=boundary(),cold=values[0],
        measured=[v for v in values[2:]],
        medians={k:statistics.median(v[k] for v in values[2:]) if values[2][k] is not None else None
                 for k in ('ttft_ms','tpot_ms','cpu_service_ms')})
