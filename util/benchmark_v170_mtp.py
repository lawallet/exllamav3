"""Matched stock/native MTP measurements against an explicitly selected package.

Every request gets a fresh generator/page table. Dynamic measurements reuse an
explicit frozen warmup-calibration snapshot, not prior measured-request state.
Baseline clean runs use the untouched installed package. Explicit experimental
arms identify and restore their process-local hooks; profiling is separate.
"""
import argparse,copy,ctypes,gc,hashlib,json,os,shutil,struct,subprocess,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'util'))
from v166_test_progress import pytest_configure
pytest_configure(None)
MODELS={
 'ds41':('D:/tabbyAPI/models/DeepSeek-V4.1-Flash-2.1bpw',65536,4096,[90,90,0]),
 'glm':('D:/tabbyAPI/models/GLM-5.3-Flash-Uncensored-EXL3-3.05bpw',65536,256,[90,44]),
 'glm-tp':('D:/tabbyAPI/models/GLM-5.3-Flash-Uncensored-EXL3-3.05bpw',65536,256,None),
 'qwen':('D:/tabbyAPI/models/Qwen3.8-Flash-Next-Uncensored-exl3-4bpw',66304,2048,None)}
MODELS['qwen-tp']=MODELS['qwen']
MODELS['deepseek4-tp']=('D:/tabbyAPI/models/turboderp_DeepSeek-V4-Flash-0731-exl3_3.04bpw',65536,256,None)

def windows_thread_status():
    """Endpoint-only scheduling metadata; never changes affinity or priority."""
    if sys.platform != 'win32':return None
    class Processor(ctypes.Structure):
        _fields_=[('group',ctypes.c_ushort),('number',ctypes.c_ubyte),('reserved',ctypes.c_ubyte)]
    class GroupAffinity(ctypes.Structure):
        _fields_=[('mask',ctypes.c_size_t),('group',ctypes.c_ushort),('reserved',ctypes.c_ushort*3)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentThread.restype=kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.GetCurrentProcessorNumberEx.argtypes=[ctypes.POINTER(Processor)]
    kernel.GetThreadGroupAffinity.argtypes=[ctypes.c_void_p,ctypes.POINTER(GroupAffinity)]
    kernel.GetThreadPriority.argtypes=[ctypes.c_void_p]
    kernel.GetPriorityClass.argtypes=[ctypes.c_void_p]
    processor=Processor();affinity=GroupAffinity();thread=kernel.GetCurrentThread()
    kernel.GetCurrentProcessorNumberEx(ctypes.byref(processor))
    if not kernel.GetThreadGroupAffinity(thread,ctypes.byref(affinity)):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(group=processor.group,processor=processor.number,
        affinity_group=affinity.group,affinity_mask=hex(affinity.mask),
        thread_priority=kernel.GetThreadPriority(thread),
        process_priority_class=kernel.GetPriorityClass(kernel.GetCurrentProcess()))

def omp(context=None,value=0):
    import torch
    lib=ctypes.CDLL('libiomp5md.dll');lib.kmp_set_blocktime.argtypes=[ctypes.c_int]
    lib.kmp_set_blocktime.restype=None;lib.kmp_get_blocktime.restype=ctypes.c_int
    lib.kmp_set_blocktime(value);actual=lib.kmp_get_blocktime();assert actual==value
    return dict(pid=os.getpid(),milliseconds=actual,device=context.get('device') if context else 'parent',
        torch_threads=torch.get_num_threads(), windows_thread=windows_thread_status(),
        environment={k:v for k,v in os.environ.items()
        if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_VISIBLE', 'TRITON_CACHE', 'OMP_', 'KMP_'))})

def isolate_triton_cache(context, root):
    from triton import knobs
    path = Path(root) / f"rank-{context['rank']}"
    path.mkdir(parents=True, exist_ok=True)
    knobs.cache.dir = str(path)
    return str(path)

def set_mode(context, enabled, graphs=True):
    from exllamav3.modules import native_plan, native_tp
    native_plan.enabled = enabled
    native_tp.hc_graphs_enabled = graphs
    context['final_ir_graphs'] = graphs
    for block in context['modules']:
        for signature, plan in getattr(block, '_native_tp_plans', {}).values():
            if hasattr(plan, 'set_graphs'):
                plan.set_graphs(graphs and getattr(block, '_native_tp_kind', None) == 'glm')

def omp_readback(context=None):
    lib=ctypes.CDLL('libiomp5md.dll');lib.kmp_get_blocktime.restype=ctypes.c_int
    return dict(pid=os.getpid(),milliseconds=lib.kmp_get_blocktime(),device=context.get('device') if context else 'parent',
        windows_thread=windows_thread_status())

def gpu_snapshot():
    return subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,pstate,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,memory.free',
                                    '--format=csv'],text=True).strip()

def cpu_tree_snapshot(runtime):
    import psutil
    result={}
    pids = {r['pid'] for r in runtime} | {p.pid for p in psutil.Process().children(recursive=True)}
    for pid in sorted(pids):
        p=psutil.Process(pid);t=p.cpu_times()
        result[pid]=dict(cpu_s=t.user+t.system,threads=p.num_threads())
    return result

def cpu_offload_snapshot(*models):
    # Endpoint-only reads: never synchronize or instrument a decode iteration.
    hosts = {m.cpu_host for model in models for m in model if getattr(m, 'cpu_host', None) is not None}
    return [dict(pid=h.proc.pid, sequence=h.seq, completed=int(h.v_jobs_head[0]),
                 issued=int(h.v_jobs_tail[0]),
                 last_slot_counts={str(d):t.cpu().tolist() for d,t in h.dev_count.items()})
            for h in sorted(hosts, key=lambda h:h.proc.pid)]

def rank_memory(context,reset=False):
    import torch
    import exllamav3
    from exllamav3.ext import exllamav3_ext
    device=context['device']
    free,total=torch.cuda.mem_get_info(device)
    if reset:torch.cuda.reset_peak_memory_stats(device)
    return dict(device=device,pid=os.getpid(),allocated=torch.cuda.memory_allocated(device),
        reserved=torch.cuda.memory_reserved(device),peak=torch.cuda.max_memory_allocated(device),
        physical_free=free,physical_total=total,torch_threads=torch.get_num_threads(),
        reduction_threads_setting=os.environ.get('EXL3_TP_REDUCE_THREADS','default'),
        package=exllamav3.__file__, extension=exllamav3_ext.__file__,
        backend=type(context['backend']).__name__,
        direct_max_wire=getattr(context['backend'],'direct_max_wire',None))

def tp_diagnostic(context,action,destination,trace):
    import cProfile
    if action=='start':
        context['mtp_profile']=cProfile.Profile();context['mtp_profile'].enable()
        if trace:
            import torch
            p=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
            p.start();context['mtp_trace']=p
    else:
        p=context.pop('mtp_profile');p.disable();p.dump_stats(destination+f'-rank{context["rank"]}.prof')
        p=context.pop('mtp_trace',None)
        if p is not None:
            p.stop();p.export_chrome_trace(destination+f'-rank{context["rank"]}-trace.json')
    return dict(rank=context['rank'],action=action)

def native_snapshot(model,draft):
    result={}
    def find(v,depth=0,path=()):
        if hasattr(v,'graph_replays'):
            return [dict(type=type(v).__name__,captures=v.graph_captures,replays=v.graph_replays,path=path)]
        if depth>3:return []
        seq=v.items() if isinstance(v,dict) else enumerate(v) if isinstance(v,(list,tuple)) else ()
        return [p for key,x in seq for p in find(x,depth+1,path+(str(key),))]
    for role,mod in (('target',model),('draft',draft)):
        for m in mod:
            plans=[p for k,v in vars(m).items() if k.startswith('_native_') for p in find(v,path=(k,))]
            if plans:result[role+':'+m.key]=plans
    if model.loaded_tp:
        from exllamav3.modules.native_tp import diagnostics
        result['tp']=model.tp_worker_dispatch_wait_multi(model.active_devices,diagnostics,())
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--case',choices=MODELS,required=True)
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--version', required=True)
    ap.add_argument('--moe-cpu-split', type=int, default=0)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--spec',type=Path,required=True)
    ap.add_argument('--history',type=int,default=5);ap.add_argument('--capacity',type=int)
    ap.add_argument('--chunk-size',type=int,help='Override prefill chunk size for bounded correctness checks')
    ap.add_argument('--verbose-load',action='store_true',help='Record autosplit capacity diagnostics')
    ap.add_argument('--tp-devices',type=int,nargs='+')
    ap.add_argument('--cuda-visible-devices',help='Expected visibility mask; preserve all devices in this mask')
    ap.add_argument('--prompt-json',type=Path,help='Recovered short prompt fixture with text and token IDs')
    ap.add_argument('--compiler-cache-from',type=Path,
        help='Clone completed same-package rank compiler caches for a bounded follow-up')
    ap.add_argument('--tune-from',type=Path,
        help='Explicit diagnostic cooperative-cache selection; requires a same-package completed seed')
    ap.add_argument('--profile',action='store_true');ap.add_argument('--trace',action='store_true')
    ap.add_argument('--telemetry',action='store_true');a=ap.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    save=lambda n,d:(out/n).write_text(json.dumps(d,indent=2,default=str),encoding='utf-8')
    specs=json.loads(a.spec.read_text());save('requests.json',specs)
    host_lengths_experiment=None
    if any(s.get('tp_host_lengths') for s in specs):
        assert a.case=='glm-tp'
        import importlib.util
        source=ROOT/'util/experiment_mtp_host_lengths.py'
        (out/'host-lengths-experiment-source.py').write_bytes(source.read_bytes())
        hook_spec=importlib.util.spec_from_file_location('host_lengths_experiment',source)
        host_lengths_experiment=importlib.util.module_from_spec(hook_spec);hook_spec.loader.exec_module(host_lengths_experiment)
    (out/'benchmark-source.py').write_bytes(Path(__file__).read_bytes())
    if a.profile or a.trace:(out/'profile-source.py').write_bytes((ROOT/'util/profile_mtp_configurations.py').read_bytes())
    if a.telemetry:(out/'telemetry-source.py').write_bytes((ROOT/'util/telemetry_mtp_configurations.py').read_bytes())
    sys.path.insert(0,str(a.package.resolve()))
    sys.path.insert(0,str(ROOT/'util'))
    from v166_test_progress import pytest_configure
    pytest_configure(None)
    import torch,exllamav3
    from exllamav3 import Config,Model,Cache,Tokenizer,Generator,Job,GreedySampler
    from exllamav3.generator.sampler import CategoricalSampler
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.version import __version__
    assert __version__==a.version and Path(exllamav3.__file__).parent==a.package.resolve()/'exllamav3'
    assert Path(ext.__file__).parent==a.package.resolve()
    assert not a.tune_from or a.compiler_cache_from
    if a.compiler_cache_from:
        seed=a.compiler_cache_from.resolve()
        assert json.loads((seed/'complete.json').read_text())['success']
        old=json.loads((seed/'environment.json').read_text())
        assert old['version']==__version__ and Path(old['package']).resolve()==Path(exllamav3.__file__).resolve()
        assert old['extension_sha256']==hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest()
        shutil.copytree(seed/'triton',out/'triton')
        provenance=dict(source=str(seed),same_package_path=True,same_version=True,
            extension_sha256=old['extension_sha256'],compiler_files=sum(p.is_file() for p in (out/'triton').rglob('*')))
        if a.tune_from:
            data=a.tune_from.read_bytes()
            assert struct.unpack('<8sII',data[:16])==(b'EX3ATUNE',1,32) and (len(data)-16)%32==0
            destination=Path(os.environ['EXLLAMAV3_TUNE_CACHE'])
            assert not destination.exists(), 'Diagnostic cache must have a fresh destination'
            destination.write_bytes(data)
            provenance.update(tuning_source=str(a.tune_from.resolve()),tuning_sha256=hashlib.sha256(data).hexdigest())
        save('cache-provenance.json',provenance)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='2,1,0'
    if a.tp_devices is not None:
        assert a.case.endswith('-tp') and len(a.tp_devices)>=2 and len(set(a.tp_devices))==len(a.tp_devices)
        assert all(0<=d<torch.cuda.device_count() for d in a.tp_devices)
    torch.set_grad_enabled(False)
    from exllamav3.modules import block_sparse_mlp_cpu, sparse_head
    block_sparse_mlp_cpu.EXPERT_STATS_DIR = str(out/'expert-profiles')
    sparse_head.TOKEN_STATS_DIR = str(out/'token-profiles')
    single_counts = dict(executions=0, builds=0)
    if a.case == 'qwen':
        from exllamav3.modules import native_plan
        original_qwen = native_plan.qwen
        class CountStages:
            def __init__(self, plan): self.plan = plan
            def __getattr__(self, key): return getattr(self.plan, key)
            def finish(self, x, y):
                self.plan.finish(x, y)
                single_counts['executions'] += 1
        def emit(*args, **kwargs):
            plan = original_qwen(*args, **kwargs)
            single_counts['builds'] += 1
            return CountStages(plan)
        native_plan.qwen = emit
    path,capacity,chunk,budgets=MODELS[a.case];capacity=a.capacity or capacity
    if a.chunk_size is not None:
        assert a.chunk_size > 0
        chunk=a.chunk_size
    # Fixed budgets make the shard plan independent of incidental free VRAM.
    tp_budgets = ([88.0 if d in (0,1) else 42.0 if d==2 else 0.0
                   for d in range(torch.cuda.device_count())] if a.case.endswith('-tp') else None)
    if tp_budgets is not None:
        assert a.tp_devices is not None
        tp_budgets = [value if d in a.tp_devices else 0.0 for d,value in enumerate(tp_budgets)]
    cfg=Config.from_directory(path)
    if a.moe_cpu_split:
        assert a.case=='ds41'
        cfg.infer_params.moe_cpu_split=a.moe_cpu_split
        cfg.infer_params.moe_cpu_threads=8
    model=Model.from_config(cfg);draft=Model.from_config(cfg,component='mtp')
    tok=Tokenizer.from_config(cfg);vision=None
    cache=Cache(model,capacity,max_batch_size=1,max_history=a.history)
    dc=Cache(draft,capacity,max_batch_size=1,max_history=a.history if a.case=='ds41' else 0)
    assert all(s.get('drafts',0)<=s.get('history',a.history) for s in specs)
    proof={'extension_sha256':hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest()}
    save('environment.json',dict(version=__version__,package=exllamav3.__file__,extension=ext.__file__,
        extension_sha256=proof['extension_sha256'],python=sys.executable,torch=torch.__version__,
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=sys.argv,environment={k:v for k,v in os.environ.items() if k.startswith(('EXL3_','CUDA_VISIBLE'))},
        model=path,config_sha256=hashlib.sha256((Path(path)/'config.json').read_bytes()).hexdigest(),
        capacity=capacity,history=a.history,chunk=chunk,budgets=budgets,tp_budgets=tp_budgets,gpus=gpu_snapshot(),
        tp_devices=a.tp_devices,cuda_devices=[dict(logical=d,name=torch.cuda.get_device_name(d),uuid=str(torch.cuda.get_device_properties(d).uuid)) for d in range(torch.cuda.device_count())]))
    t=time.perf_counter()
    if a.case=='ds41':
        vision=Model.from_config(cfg,component='vision');vision.load(use_per_device=budgets)
        draft.load(use_per_device=[90,0,0])
    else:draft.load(device='cuda:0',max_chunk_size=chunk,max_batch_size=1)
    if a.case.endswith('-tp'):
        model.load(tensor_p=True,tp_backend='native',use_per_device=tp_budgets,max_chunk_size=chunk,max_batch_size=1)
        if a.tp_devices is not None:assert set(model.active_devices)==set(a.tp_devices),model.active_devices
        save('rank-triton-caches.json', model.tp_worker_dispatch_wait_multi(
            model.active_devices, isolate_triton_cache, (str(out/'triton'),)))
    elif budgets:model.load(use_per_device=budgets,max_chunk_size=chunk,max_batch_size=1,verbose=a.verbose_load)
    else:model.load(device='cuda:0',max_chunk_size=chunk,max_batch_size=1)
    draft.attach_to(model)
    # Explicit device loads intentionally leave Model.active_devices empty.
    memory_devices=sorted({torch.device(m.device).index for mod in (model,draft) for m in mod.modules
                           if m.device is not None and torch.device(m.device).type=='cuda'} | set(model.active_devices))
    placement={r:[dict(key=m.key,device=str(m.device),attention=str(getattr(getattr(m,'attn',None),'device',None)))
                  for m in mod.modules] for r,mod in (('target',model),('draft',draft))}
    if a.case=='ds41':
        assert all(p['device'] in ('cuda:0','cuda:1') for p in placement['target'] if p['attention']!='None')
        ngrams=[dict(key=m.key,mode=m.mode) for m in model if hasattr(m,'prefetch_stats')]
        assert ngrams and all(x['mode']=='fp16_disk' for x in ngrams)
    else:ngrams=[]
    if a.case=='glm':
        assert Counter(p['device'] for p in placement['target'] if p['attention']!='None')=={'cuda:0':35,'cuda:1':10}
    if a.case=='qwen':
        assert {p['device'] for r in placement.values() for p in r if p['device'].startswith('cuda')}=={'cuda:0'}
    cpu_experts=[m.key for mod in (model,draft) for m in mod
                 if getattr(m,'cpu_offload',False) or getattr(m,'cpu_split_first',None) is not None]
    if not a.moe_cpu_split:
        assert not cpu_experts,('Unexpected CPU expert offload',cpu_experts)
    else:
        assert cpu_experts, 'Requested CPU expert split was not activated'
    save('loaded.json',dict(seconds=time.perf_counter()-t,placement=placement,target_caps=model.caps,draft_caps=draft.caps,
        target_output_device=str(model.output_device),tp_output_device=model.tp_output_device if model.loaded_tp else None,
        threads=torch.get_num_threads(),ngrams=ngrams,cpu_expert_offload=cpu_experts,capacity=capacity,history=a.history,tp_plan=model.plan if model.loaded_tp else None))
    if out.parent == ROOT/'native-results/v1.7.0-integration/candidate-extra':
        reference = ROOT/'native-results/v1.7.0-integration/baseline-extra'/out.name/'loaded.json'
        assert reference.exists(), 'Matched baseline placement is required before candidate timing'
        baseline_placement = json.loads(reference.read_text())
        candidate_placement = json.loads((out/'loaded.json').read_text())
        for key in ('placement','tp_plan','target_output_device','tp_output_device','ngrams',
                    'cpu_expert_offload','capacity','history'):
            assert baseline_placement[key] == candidate_placement[key], ('Unmatched model placement', key)
    gc.collect();torch.cuda.empty_cache()
    prompts={}
    if a.case=='ds41':
        for context,rel in [('short','timing'),('8k','context8k'),('65k','context65k')]:
            prompts[context]=tok.encode(json.loads((ROOT/f'native-results/deepseek-v41/graph-http/{rel}/prompt.json').read_text())['text'],add_bos=False,encode_special_tokens=True)
        assert prompts['short'].shape[1]==177 and prompts['8k'].shape[1]==8192
        prompts['65k']=torch.cat((prompts['65k'][:,:64502],prompts['65k'][:,-2:]),dim=1)
    else:
        prompt_file=ROOT/('doc/native_qwen_prompt.txt' if a.case in ('qwen','qwen-tp') else 'doc/native_glm53_prompt.txt')
        prompts['short']=tok.encode(prompt_file.read_text(encoding='utf-8'),encode_special_tokens=True)
        if a.case in ('qwen','qwen-tp'):
            full=torch.tensor(json.loads((ROOT/'native-results/long-qsa-39b6a5e-64k/prompt-token-ids.json').read_text()),dtype=torch.long)
        else:
            body='\n'.join(f'Record {i}: river level {i%97}; station {i%31}; note {(i*17)%101}. Explain observations using the recorded measurements.' for i in range(7000))
            full=tok.encode(model.default_chat_prompt(body+'\nSummarize the records and explain how to compare changes over time.'),encode_special_tokens=True)
        for context,n in [('8k',8192),('65k',64504)]:prompts[context]=torch.cat((full[:,:n-2],full[:,-2:]),dim=1)
    prompts['prose']=tok.encode(model.default_chat_prompt('Write a detailed engineering guide to diagnosing intermittent performance problems in a multi-GPU inference server. Explain experimental design, measurement pitfalls, resource contention, and how to validate a fix. Include worked examples and finish with a practical checklist.'),encode_special_tokens=True)
    if a.prompt_json is not None:
        # Reuse the recovered real-generation fixture; do not substitute GLM's prompt.
        fixture=json.loads(a.prompt_json.read_text())
        prompts['short']=tok.encode(fixture['text'],encode_special_tokens=True)
        assert prompts['short'].tolist()==fixture['ids']
    assert a.case!='deepseek4-tp' or a.prompt_json is not None, 'Supply the recovered DeepSeek prompt fixture'
    save('prompts.json',{k:v.tolist() for k,v in prompts.items()})
    references={};calibration={};monitor=None;cpu_work_observed=False
    if a.telemetry:
        monitor=subprocess.Popen([sys.executable,'-I',str(ROOT/'util/telemetry_mtp_configurations.py'),
            '--pid',str(os.getpid()),
            '--output',str(out/'telemetry')],creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for index,s in enumerate(specs):
            name=s['name'];drafts=s.get('drafts',0);dynamic=s.get('dynamic',False);confidence=s.get('confidence',.4)
            history=s.get('history',a.history)
            if history!=cache.max_history:
                assert a.case=='glm','Cache-history reload is only configured for layer-split GLM'
                reload_start=time.perf_counter()
                for d in memory_devices:torch.cuda.synchronize(d)
                model.unload();draft.unload()
                cache.detach_from_model();dc.detach_from_model()
                del cache,dc,model,draft
                gc.collect();torch.cuda.empty_cache()
                cfg=Config.from_directory(path)
                model=Model.from_config(cfg);draft=Model.from_config(cfg,component='mtp')
                cache=Cache(model,capacity,max_batch_size=1,max_history=history)
                dc=Cache(draft,capacity,max_batch_size=1,max_history=0)
                draft.load(device='cuda:0',max_chunk_size=chunk,max_batch_size=1)
                model.load(use_per_device=budgets,max_chunk_size=chunk,max_batch_size=1);draft.attach_to(model)
                gc.collect();torch.cuda.empty_cache()
                save(name+'-reload.json',dict(history=history,seconds=time.perf_counter()-reload_start,
                    placement=[dict(key=m.key,device=str(m.device)) for m in model.modules]))
                assert Counter(str(m.device) for m in model.modules if getattr(m,'attn',None) is not None)=={'cuda:0':35,'cuda:1':10}
            context=s.get('context','short');seed=s.get('seed',1234);stochastic=s.get('sampling','greedy')!='greedy'
            tokens=s.get('tokens',1024);warm=s.get('warm',False);block=s.get('omp',0)
            from exllamav3.modules import native_plan
            native_plan.enabled=s.get('native',True)
            from exllamav3.modules import transformer
            transformer._native_qwen_enabled = native_plan.enabled and a.case in ('qwen', 'qwen-tp')
            transformer._native_glm_enabled = native_plan.enabled and a.case in ('glm', 'glm-tp')
            if model.loaded_tp:
                model.tp_dispatch_all(set_mode,(native_plan.enabled,True))
            if a.case=='ds41':draft.draft_conf_threshold=s.get('dspark_conf',.5)
            runtime=[omp(value=block)]
            if model.loaded_tp:
                runtime += [model.tp_worker_dispatch_single(d,omp,(block,)) for d in model.active_devices+[-1] if d!=model.tp_output_device]
            restore_experiment=None;experiment_counters=None
            if s.get('tp_host_lengths'):
                restore_experiment,experiment_counters=host_lengths_experiment.install(model)
            gen=Generator(model,cache,tok,draft_model=draft if drafts else None,draft_cache=dc if drafts else None,
                num_draft_tokens=drafts,dynamic_draft_tokens=dynamic,draft_confidence=confidence,
                max_batch_size=1,max_chunk_size=chunk,ngram_match_min=0,record_draft_stats=True)
            key=(history,drafts,dynamic,confidence,s.get('dspark_conf',.5),context,stochastic,seed)
            if dynamic and key in calibration:gen.draft_calibrator=copy.deepcopy(calibration[key])
            initial_cal=copy.deepcopy(vars(gen.draft_calibrator)) if gen.draft_calibrator else None
            ids=prompts[context];assert ids.shape[1]+tokens+max(drafts,5 if a.case=='ds41' else drafts)+1<=capacity
            job=Job(ids.clone(),max_new_tokens=tokens,min_new_tokens=tokens,stop_conditions=cfg.eos_token_id_list,
                    sampler=CategoricalSampler(temperature=.8) if stochastic else GreedySampler(),seed=seed,identifier='0')
            graph_before=native_snapshot(model,draft);gpu_before=gpu_snapshot()
            single_before = dict(single_counts)
            memory_before=[dict(device=d,allocated=torch.cuda.memory_allocated(d),reserved=torch.cuda.memory_reserved(d)) for d in memory_devices]
            rank_memory_before=model.tp_worker_dispatch_wait_multi(model.active_devices,rank_memory,(True,)) if model.loaded_tp else None
            for d in memory_devices:
                torch.cuda.synchronize(d);torch.cuda.reset_peak_memory_stats(d)
            profiler=None
            diagnostic=(a.profile or a.trace) and not warm and s.get('diagnostic',True)
            if diagnostic:
                import importlib.util
                spec=importlib.util.spec_from_file_location('mtp_diagnostics',ROOT/'util/profile_mtp_configurations.py')
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                profiler=module.Diagnostics(model,draft,gen,out/name,a.trace,tp_diagnostic)
            cpu_tree_before=cpu_tree_snapshot(runtime)
            offload_before=cpu_offload_snapshot(model,draft)
            start_ns=time.time_ns();start=time.perf_counter();cpu=time.process_time();advances=[];ending=None;zero_draft_rounds=0
            control_window={} if a.profile and not warm and not diagnostic else None
            try:
                gen.enqueue(job)
                while gen.num_remaining_jobs():
                    previous=job.new_tokens
                    previous_stats=len(job.draft_stats)
                    if control_window is not None:
                        if job.new_tokens>=16 and 'begin_ns' not in control_window:
                            control_window.update(begin_ns=time.perf_counter_ns(),begin_tokens=job.new_tokens,cpu_begin=time.process_time())
                        if job.new_tokens>=144 and 'end_ns' not in control_window:
                            control_window.update(end_ns=time.perf_counter_ns(),end_tokens=job.new_tokens,cpu_end=time.process_time())
                    if profiler:profiler.tick(job)
                    for event in gen.iterate():
                        if event.get('stage')=='error':raise event['error']
                        if event.get('eos'):ending=event
                    if job.new_tokens>previous:
                        advances.append(job.new_tokens-previous)
                        if len(job.draft_stats)==previous_stats:zero_draft_rounds+=1
                elapsed=time.perf_counter()-start;cpu_s=time.process_time()-cpu;end_ns=time.time_ns()
                cpu_tree_after=cpu_tree_snapshot(runtime)
                offload_after=cpu_offload_snapshot(model,draft)
                nonempty_cpu_slots=any(n > 0 for h in offload_after for counts in h['last_slot_counts'].values() for n in counts)
                cpu_work_observed |= nonempty_cpu_slots
                runtime_after=[omp_readback()]
                if model.loaded_tp:
                    runtime_after += [model.tp_worker_dispatch_single(d,omp_readback,()) for d in model.active_devices+[-1] if d!=model.tp_output_device]
                expected_block=block['milliseconds'] if isinstance(block,dict) else block
                assert all(r['milliseconds']==expected_block for r in runtime_after),runtime_after
                if profiler:profiler.close()
                assert ending is not None
                stats=list(job.draft_stats);windows=Counter(x[1] for x in stats);accepted=Counter(x[2] for x in stats)
                record=dict(name=name,settings=s,warm=warm,
                    instrumented=dict(profile=a.profile and diagnostic,trace=a.trace and diagnostic,telemetry=a.telemetry),
                    cache_history=history,
                    experimental_host_lengths=experiment_counters,
                    sampling=dict(kind='categorical' if stochastic else 'greedy',temperature=.8 if stochastic else 0,seed=seed),
                    request_start_ns=start_ns,response_end_ns=end_ns,
                    backend_timestamps=dict(first_prefill=job.time_first_prefill,first_token=job.time_first_token,last_token=job.time_last_token),
                    unprofiled_diagnostic_window=control_window,
                    wall_s=elapsed,cpu_s=cpu_s,cpu_core_equivalents=cpu_s/elapsed,cpu_scope='parent process',runtime=runtime,
                    runtime_after=runtime_after,
                    cpu_tree=dict(before=cpu_tree_before,after=cpu_tree_after,
                        core_equivalents=sum(cpu_tree_after[p]['cpu_s']-v['cpu_s'] for p,v in cpu_tree_before.items())/elapsed,
                        scope='Parent and all child processes, including CPU expert workers; whole request including prefill; endpoint reads outside timing'),
                    cpu_offload_before=offload_before,cpu_offload_after=offload_after,
                    nonempty_cpu_slots=nonempty_cpu_slots,
                    generator=dict(drafts=gen.num_draft_tokens,dynamic=gen.dynamic_draft,max_q_size=gen.max_q_size if hasattr(gen,'max_q_size') else None),
                    job={k:ending[k] for k in ('prompt_tokens','cached_tokens','new_tokens','time_prefill','time_generate','eos_reason')},
                    ids=job.sequences[0].sequence_ids.torch().tolist(),accepted=job.accepted_draft_tokens,rejected=job.rejected_draft_tokens,
                    draft_stats=stats,window_distribution=dict(windows),accepted_distribution=dict(accepted),
                    zero_draft_rounds=zero_draft_rounds,
                    verification_window_distribution={**dict(windows),0:zero_draft_rounds},
                    advance_distribution=dict(Counter(advances)),decode_iterations=len(advances),
                    mean_tokens_advanced=sum(advances)/len(advances),
                    calibration_before=initial_cal,calibration_after=vars(gen.draft_calibrator) if gen.draft_calibrator else None,
                    graph_before=graph_before,graph_after=native_snapshot(model,draft),gpu_before=gpu_before,gpu_after=gpu_snapshot(),
                    single_native_before=single_before, single_native_after=dict(single_counts),
                    memory_before=memory_before,
                    rank_memory_before=rank_memory_before,
                    rank_memory_after=model.tp_worker_dispatch_wait_multi(model.active_devices,rank_memory,()) if model.loaded_tp else None,
                    memory=[dict(device=d,allocated=torch.cuda.memory_allocated(d),reserved=torch.cuda.memory_reserved(d),peak=torch.cuda.max_memory_allocated(d)) for d in memory_devices])
                save(name+'.json',record)  # Retain diagnostics even if a native/parity assertion fails.
                if a.moe_cpu_split:
                    assert sum(h['sequence'] for h in offload_after) > sum(h['sequence'] for h in offload_before), name
                if a.case == 'qwen':
                    assert (single_counts['executions'] > single_before['executions']) == s.get('native',True), name
                def activity(snapshot):
                    if 'tp' in snapshot:
                        return sum(b['executions'] for rank in snapshot['tp'] for b in rank['blocks'])
                    return sum(p['replays'] for plans in snapshot.values() for p in plans)
                if a.case=='ds41' or model.loaded_tp:
                    increased=activity(record['graph_after']) > activity(record['graph_before'])
                    assert increased == s.get('native',True), (name,'native execution evidence',increased)
                if a.case=='ds41' and s.get('native',True):
                    for role in ('target:', 'draft:') if drafts else ('target:',):
                        def role_replays(snapshot):
                            return sum(p['replays'] for key, plans in snapshot.items()
                                       if key.startswith(role) for p in plans)
                        assert role_replays(record['graph_after']) > role_replays(record['graph_before']), (name,role)
                sig=(record['ids'],record['accepted'],record['rejected'],stats)
                refkey=key+(tokens,json.dumps(initial_cal,sort_keys=True))
                record['same_configuration_exact']=refkey not in references or references[refkey]==sig
                save(name+'.json',record)
                # Three-rank CPU reductions are arrival ordered; retain mismatches as evidence.
                if not model.loaded_tp or len(model.active_devices)==2:
                    assert record['same_configuration_exact'],(name,'repeatability mismatch')
                references.setdefault(refkey,sig)
                assert ending['cached_tokens']==0 and ending['new_tokens']==tokens
                if warm and dynamic and not s.get('freeze_calibration',False):
                    calibration[key]=copy.deepcopy(gen.draft_calibrator)
                print(json.dumps(dict(name=name,tps=tokens/ending['time_generate'],prefill=ending['time_prefill'],
                    accepted=record['accepted'],rejected=record['rejected'],windows=dict(windows),
                    calibration_labels=record['calibration_after']['total'] if record['calibration_after'] else None)),flush=True)
            finally:
                if profiler:profiler.close()
                gen.close()
                if restore_experiment:restore_experiment()
                # Stream events retain the Job, which retains its Generator/cache.
                # Drop those references before reloading or creating the next generator.
                event=ending=profiler=None
                del gen,job
                gc.collect()
                save(name+'-retired.json',dict(memory=[dict(device=d,allocated=torch.cuda.memory_allocated(d),reserved=torch.cuda.memory_reserved(d)) for d in memory_devices]))
        assert not a.moe_cpu_split or cpu_work_observed, 'No nonempty CPU expert jobs observed in endpoint samples'
        save('complete.json',dict(success=True,requests=len(specs),cpu_work_observed=cpu_work_observed))
    finally:
        if monitor:
            (out/'telemetry/stop').touch();monitor.wait(timeout=30)
        model.unload();draft.unload()
        if vision:vision.unload()

if __name__=='__main__':main()
