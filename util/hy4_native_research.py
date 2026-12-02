"""Read-only HY4 evidence and stock benchmark; run with Tabby's Python.

All runtime edits are local diagnostic wrappers, restored after profiling.
"""
import argparse, collections, ctypes, gc, hashlib, json, os, struct, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path('D:/tabbyAPI/models/turboderp_Hy4-flash-exl3_sc_4.00bpw')
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '2,1,0'
assert os.environ.get('EXL3_NGRAM_STREAM') == '1'
sys.dont_write_bytecode = True
# Reuse the repository's existing Windows CRT bootstrap.
sys.path.insert(0, str(ROOT))
from util.v166_test_progress import pytest_configure
pytest_configure(None)
sys.path.remove(str(ROOT))
for key in list(os.environ):
    if key.startswith('EXL3_NATIVE_'):
        os.environ[key] = '0'
os.environ['EXL3_NATIVE_PLAN'] = '0'
os.environ['EXL3_NATIVE_MOE_ASSIGN'] = '0'

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def command(*args):
    r = subprocess.run(args, capture_output=True, text=True)
    return dict(returncode=r.returncode, stdout=r.stdout, stderr=r.stderr)

def memory():
    import torch, psutil
    return dict(host=psutil.virtual_memory()._asdict(), process=psutil.Process().memory_info()._asdict(),
        gpu=[dict(device=i, free_total=torch.cuda.mem_get_info(i), allocated=torch.cuda.memory_allocated(i),
                  reserved=torch.cuda.memory_reserved(i), peak=torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())])

def rank_evidence(context, cache_root=None):
    import torch,exllamav3
    from exllamav3.modules.ngram_embedding import NGramEmbedding
    if cache_root:
        sys.path.insert(0,str(ROOT))
        from util.validate_native_tp import isolate_triton_cache
        isolate_triton_cache(context,cache_root)
        sys.path.remove(str(ROOT))
    grams=[m for module in context['modules'] for m in module if isinstance(m,NGramEmbedding)]
    return dict(rank=context['rank'],device=context['device'],pid=os.getpid(),package=exllamav3.__file__,
        ngrams=[dict(key=m.key,mode=m.mode,on_disk=m.table.on_disk,stats=m.prefetch_stats) for m in grams],
        allocated=torch.cuda.memory_allocated(context['device']),reserved=torch.cuda.memory_reserved(context['device']))

def facts(out):
    import torch, exllamav3, exllamav3_ext, psutil
    from exllamav3.version import __version__
    package = Path(exllamav3.__file__).parent
    diffs = [str(p.relative_to(ROOT)) for p in (ROOT/'exllamav3').rglob('*.py')
             if not (package/p.relative_to(ROOT/'exllamav3')).exists() or p.read_bytes() != (package/p.relative_to(ROOT/'exllamav3')).read_bytes()]
    headers = {}; failures = []
    for p in MODEL.glob('*.safetensors'):
        with p.open('rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
        tensors = {k:v for k,v in h.items() if k != '__metadata__'}
        for k,v in tensors.items():
            if v['data_offsets'][1]+8+n > p.stat().st_size: failures.append([p.name,k,'truncated'])
        headers[p.name] = tensors
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())
    for k,f in index['weight_map'].items():
        if k not in headers.get(f, {}): failures.append([f,k,'missing'])
    quant = json.loads((MODEL/'quantization_config.json').read_text())
    save(out/'quantization-summary.json', dict(type=type(quant).__name__, top_keys=list(quant)[:30], sample={k:quant[k] for k in list(quant)[:2]}))
    save(out/'headers.json', headers)
    save(out/'facts.json', dict(branch=command('git','branch','--show-current'),head=command('git','rev-parse','HEAD'),
        status=command('git','status','--short'),python=sys.version,executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
        exllamav3=__version__,package=str(package),extension=exllamav3_ext.__file__,extension_sha256=hashlib.sha256(Path(exllamav3_ext.__file__).read_bytes()).hexdigest(),
        source_python_differences=diffs,stdio=ctypes.CDLL('ucrtbase.dll')._getmaxstdio(),
        env={k:v for k,v in os.environ.items() if k.startswith(('EXL3_','CUDA_'))},
        devices=[dict(logical=i,name=p.name,uuid=str(p.uuid),capability=[p.major,p.minor],total=p.total_memory,sm=p.multi_processor_count)
                 for i in range(torch.cuda.device_count()) for p in [torch.cuda.get_device_properties(i)]],
        peer=[[torch.cuda.can_device_access_peer(i,j) if i!=j else None for j in range(torch.cuda.device_count())] for i in range(torch.cuda.device_count())],
        memory=memory(),smi=command('nvidia-smi','-q'),topology=command('nvidia-smi','topo','-m'),
        checkpoint=str(MODEL.resolve()),files={p.name:p.stat().st_size for p in MODEL.iterdir() if p.is_file()},
        checkpoint_failures=failures,tensors=sum(map(len,headers.values())),config=json.loads((MODEL/'config.json').read_text())))
    assert not failures, failures[:10]
    print('Facts saved', flush=True)

def run(a):
    if a.package:sys.path.insert(0,str(a.package.resolve()))
    import torch, exllamav3
    from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job, GreedySampler
    from exllamav3.modules.ngram_embedding import NGramEmbedding
    assert Path(exllamav3.__file__).is_relative_to(a.package.resolve() if a.package else Path('D:/tabbyAPI/venv'))
    if a.native:
        assert (Path(exllamav3.__file__).parent/'modules/native_hy4.py').is_file(), \
            'The rejected HY4 implementation is archived in native-results/hy4-flash/guarded-v1; production is restored.'
    from exllamav3.modules import native_plan
    sys.path.insert(0,str(ROOT))
    from util.hy4_native_validation import audit,clear_cache,cache_hashes,native_snapshot,region_snapshot
    sys.path.remove(str(ROOT))
    out=a.output; out.mkdir(parents=True,exist_ok=True)
    (out/'harness.py').write_bytes(Path(__file__).read_bytes())
    save(out/'invocation.json',dict(argv=sys.argv,pid=os.getpid()))
    save(out/'source.json',dict(package=exllamav3.__file__,native_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(exllamav3.__file__).parent/'modules').glob('native*.py')}))
    import exllamav3_ext
    save(out/'extension.json',dict(path=exllamav3_ext.__file__,
        sha256=hashlib.sha256(Path(exllamav3_ext.__file__).read_bytes()).hexdigest(),
        identity_abi=getattr(exllamav3_ext,'native_identity_hc_abi',None)))
    cfg=Config.from_directory(str(MODEL)); model=Model.from_config(cfg); tok=Tokenizer.from_config(cfg)
    cache=Cache(model,a.capacity,max_batch_size=3,max_history=6 if a.drafts else 0)
    draft=Model.from_config(cfg,component='mtp') if a.drafts else None
    draft_cache=Cache(draft,a.capacity,max_batch_size=3,max_history=0) if draft else None
    save(out/'config-runtime.json',dict(components=list(cfg.model_classes),caps=model.caps,env={k:v for k,v in os.environ.items() if k.startswith(('EXL3_','CUDA_'))}))
    start=time.perf_counter()
    with torch.inference_mode():
        if draft: draft.attach_to(model)
        if a.topology=='single': model.load(device='cuda:0',max_chunk_size=a.chunk,max_batch_size=3,draft_model=draft)
        elif a.topology.startswith('tp'):
            model.load(tensor_p=True,tp_backend='native',reserve_per_device=[1,1,-1] if a.topology=='tp2' else [1,1,1],max_chunk_size=a.chunk,max_batch_size=3)
        else: model.load(use_per_device=a.budgets,max_chunk_size=a.chunk,max_batch_size=3,draft_model=draft)
        ranks=model.tp_worker_dispatch_wait_multi(model.active_devices,rank_evidence,(str((out/'triton').resolve()),)) if model.loaded_tp else None
        grams=[m for m in model if isinstance(m,NGramEmbedding)] if not model.loaded_tp else []
        if ranks:save(out/'ranks.json',ranks)
        save(out/'loaded.json',dict(seconds=time.perf_counter()-start,placement=[dict(key=m.key,device=str(m.device)) for m in model.modules],
            ngrams=[dict(key=m.key,mode=m.mode,on_disk=m.table.on_disk,rows=m.num_rows,head_dim=m.head_dim,K=m.K,stores=[type(s).__name__ for s in m.table.stores]) for m in grams],
            memory=memory(),caps=model.caps,draft_caps=draft.caps if draft else None))
        if ranks:
            all_grams=[g for r in ranks for g in r['ngrams']]
            assert len(all_grams)==4 and all(g['on_disk'] for g in all_grams)
        else:assert grams and all(m.table.on_disk for m in grams)
        assert not any(getattr(m,'cpu_offload',False) for m in model)
        monitor=None
        if a.telemetry:
            monitor=subprocess.Popen([sys.executable,'-I',str(ROOT/'util/telemetry_mtp_configurations.py'),
                '--pid',str(os.getpid()),'--output',str(out/'telemetry')],creationflags=subprocess.CREATE_NO_WINDOW)
        specs=json.loads(a.spec.read_text())
        sys.path.insert(0,str(ROOT))
        from util.hy4_execution_probe import install as install_execution_probe
        execution_start,execution_snapshot,execution_close=install_execution_probe(model,draft,instrument_mlp=not a.native)
        (out/'execution-probe.py').write_bytes((ROOT/'util/hy4_execution_probe.py').read_bytes())
        sys.path.remove(str(ROOT))
        stage_restore=stage_counts=None
        if any(s.get('stage_graphs') for s in specs):
            sys.path.insert(0,str(ROOT))
            from util.hy4_stage_probe import install
            stage_restore,stage_counts=install(model)
            (out/'probe-source.py').write_bytes((ROOT/'util/hy4_stage_probe.py').read_bytes())
            sys.path.remove(str(ROOT))
        prompts={
            'creative':'Write an extended story about a cartographer who discovers that a river changes course whenever someone tells a lie. Develop the characters through dialogue and vivid scenes.',
            'coding':'Implement a bounded LRU cache in Python. Explain eviction, provide complete code, and write tests covering updates, capacity, and missing keys.'}
        for spec in specs:
            execution_start({**spec,'host_timing':False})
            host_started=False
            nsys_started=False
            native_plan.enabled=spec.get('native',a.native)
            if spec.get('drop_tensor_cache'):
                from exllamav3.util.tensor import g_tensor_cache
                torch.cuda.synchronize();g_tensor_cache.drop_all()
            if a.native:
                from exllamav3.modules import native_hy4
                native_hy4.compiled_guards_enabled=spec.get('compiled_guards',False)
                region_mode=spec.get('native_regions',False)
                if native_hy4.regions_enabled != region_mode:
                    for b in model.modules:
                        if hasattr(b,'_native_hy4'):b._native_hy4.clear()
                native_hy4.regions_enabled=region_mode
                from exllamav3.modules import native_regions
                wide_mode=spec.get('native_wide',True)
                if getattr(native_regions,'wide_enabled',False)!=wide_mode:
                    for b in model.modules:getattr(b,'_native_hy4',{}).clear()
                native_regions.wide_enabled=wide_mode
                from exllamav3.modules import native_hy4_aux
                native_hy4_aux.enabled=spec.get('native_aux',False)
                from exllamav3.modules import native_hy4_state
                native_hy4_state.updates_enabled=spec.get('native_update',False)
                native_hy4_state.draft_enabled=spec.get('native_draft_correct',False)
                try:
                    from exllamav3.modules import native_hy4_selection
                    native_hy4_selection.enabled=spec.get('native_tile_merge',False)
                    native_hy4_selection.expand_enabled=spec.get('native_pool_expand',False)
                except ImportError:pass
            if stage_counts is not None:stage_counts['enabled']=spec.get('stage_graphs',False)
            restore=[]
            if 'omp' in spec:
                sys.path.insert(0,str(ROOT))
                from util.benchmark_mtp_configurations import omp
                omp(value=spec['omp'])
                if model.loaded_tp:
                    model.tp_worker_dispatch_wait_multi(model.active_devices,rank_omp,(spec['omp'],))
                sys.path.remove(str(ROOT))
            if spec.get('prefetch_decode') or spec.get('prefetch_worker'):
                from types import MethodType
                for layer in model.modules:
                    if not hasattr(layer,'ple_embedding') or not layer.stateless: continue
                    original=layer.prefetch
                    def prefetch(self, input_ids, params, original=original, worker=spec.get('prefetch_worker')):
                        if tuple(input_ids.shape)==(1,1):
                            history,_,_=self._state_history(self._prepare_ids(input_ids),params)
                            if worker:
                                ng=self.ple_embedding
                                ng.table.prefetch(history,ng.num_heads,ng._resolve)
                            else: self.ple_embedding.prefetch_decode(history)
                        else: original(input_ids,params)
                    layer.prefetch=MethodType(prefetch,layer)
                    restore.append((layer,'prefetch',original))
            gen=Generator(model,cache,tok,max_batch_size=3,max_chunk_size=a.chunk,ngram_match_min=0,
                draft_model=draft if spec.get('drafts',a.drafts) else None,draft_cache=draft_cache if spec.get('drafts',a.drafts) else None,num_draft_tokens=spec.get('drafts',a.drafts),record_draft_stats=True)
            ids=[]
            for i in range(spec.get('concurrency',1)):
                text=prompts[spec.get('workload','creative')]+f'\nSession {i}: give this response a distinct setting and examples.'
                target=spec.get('context',0)
                if target:
                    body='\n'.join(f'Record {j}: station {j%31}, river level {j%97}, observation {(j*17)%101}.' for j in range(target//8+200))
                    full=tok.encode(model.default_chat_prompt(body+'\n'+text),encode_special_tokens=True)
                    tail=tok.encode(text,encode_special_tokens=True)
                    full=torch.cat((full[:,:target-tail.shape[1]-2],tail,full[:,-2:]),1)
                    assert full.shape[1]==target
                else: full=tok.encode(model.default_chat_prompt(text),encode_special_tokens=True)
                ids.append(full)
            save(out/(spec['name']+'-prompts.json'),[x.tolist() for x in ids])
            jobs=[Job(x,max_new_tokens=spec['tokens'],min_new_tokens=spec['tokens'],stop_conditions=[],sampler=GreedySampler(),seed=1234,identifier=str(i)) for i,x in enumerate(ids)]
            audit_records=audit_restore=None
            if spec.get('audit'):
                clear_cache(cache)
                audit_records,audit_restore=audit(model)
            for i in range(torch.cuda.device_count()): torch.cuda.synchronize(i)
            profile=None; cpu_profile=None
            if spec.get('profile'):
                import cProfile
                cpu_profile=cProfile.Profile()
                profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
            elif spec.get('cuda_trace'):
                profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
            start_ns=time.time_ns()
            start=time.perf_counter(); cpu=time.process_time(); first={}; arrivals=collections.defaultdict(list); endings={}; profiling=False
            gen.enqueue(jobs)
            try:
                while gen.num_remaining_jobs():
                    if not host_started and min(j.new_tokens for j in jobs)>=16:
                        execution_start(spec);host_started=True
                        if spec.get('nsys'):
                            torch.cuda.cudart().cudaProfilerStart();nsys_started=True
                    if profile and not profiling and min(j.new_tokens for j in jobs)>=16:
                        profile.start()
                        if cpu_profile:cpu_profile.enable()
                        profiling=True
                    prev=[j.new_tokens for j in jobs]
                    for event in gen.iterate():
                        if event.get('eos'): endings[event['identifier']]=event
                    now=time.perf_counter()
                    for i,j in enumerate(jobs):
                        if j.new_tokens>prev[i]:
                            first.setdefault(i,now-start);arrivals[i].append([now-start,j.new_tokens-prev[i]])
                elapsed=time.perf_counter()-start;cpu_elapsed=time.process_time()-cpu
            except BaseException:
                # Preserve the first CUDA failure before generator/allocator
                # teardown can throw again on an already poisoned context.
                import traceback
                traceback.print_exc();sys.stderr.flush();sys.stdout.flush()
                if spec.get('drop_tensor_cache'):os._exit(1)
                raise
            finally:
                if nsys_started:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                if profiling:
                    if cpu_profile:cpu_profile.disable()
                    profile.stop();profile.export_chrome_trace(str(out/(spec['name']+'-trace.json')))
                    if cpu_profile:cpu_profile.dump_stats(str(out/(spec['name']+'.prof')))
                gen.close()
                if audit_restore:audit_restore()
                for obj,key,original in restore: setattr(obj,key,original)
            rows=[]
            for i,j in enumerate(jobs):
                e=endings[str(i)]
                rows.append(dict(job={k:e.get(k) for k in ('new_tokens','prompt_tokens','cached_tokens','time_prefill','time_generate','eos_reason')},
                    ttft=first[i],arrivals=arrivals[i],tokens=j.sequences[0].sequence_ids.torch().tolist(),
                    accepted=j.accepted_draft_tokens,rejected=j.rejected_draft_tokens,draft_stats=j.draft_stats))
            save(out/(spec['name']+'.json'),dict(spec=spec,start_ns=start_ns,end_ns=start_ns+int(elapsed*1e9),wall_s=elapsed,cpu_s=cpu_elapsed,jobs=rows,memory=memory(),stage_probe=stage_counts,native=native_snapshot(model),audit=audit_records,cache_hashes=cache_hashes(cache) if spec.get('audit') else None,rank_evidence=model.tp_worker_dispatch_wait_multi(model.active_devices,rank_evidence,()) if model.loaded_tp else None,ngrams=[dict(key=m.key,mode=m.mode,stats=m.prefetch_stats) for m in grams]))
            save(out/(spec['name']+'-execution.json'),execution_snapshot())
            save(out/(spec['name']+'-native-regions.json'),region_snapshot(model,draft))
            print(json.dumps(dict(name=spec['name'],seconds=elapsed,decode_tps=[(r['job']['new_tokens']-1)/r['job']['time_generate'] for r in rows])),flush=True)
            del gen,jobs;gc.collect()
        if stage_restore:stage_restore()
        execution_close()
        model.unload()
        if draft: draft.unload()
        if monitor:
            (out/'telemetry/stop').touch();monitor.wait(timeout=30)
        save(out/'complete.json',dict(success=True))

def rank_omp(context,value):
    sys.path.insert(0,str(ROOT))
    from util.benchmark_mtp_configurations import omp
    result=omp(context,value)
    sys.path.remove(str(ROOT))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['facts','run']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--spec',type=Path);p.add_argument('--topology',default='single');p.add_argument('--budgets',type=float,nargs='+')
    p.add_argument('--capacity',type=int,default=16384);p.add_argument('--chunk',type=int,default=2048);p.add_argument('--drafts',type=int,default=0)
    p.add_argument('--telemetry',action='store_true')
    p.add_argument('--package',type=Path);p.add_argument('--native',action='store_true')
    a=p.parse_args()
    if a.native:
        os.environ['EXL3_NATIVE_PLAN']='1';os.environ['EXL3_NATIVE_HY4_GRAPHS']='1'
    if a.mode=='facts': facts(a.output)
    else: run(a)
