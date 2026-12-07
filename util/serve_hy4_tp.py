"""Installed Tabby TP diagnostics, using the established authenticated fixture."""
from pathlib import Path
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
sys.path.insert(0,str(Path(__file__).resolve().parent))
import serve_hy4_native as base
from exllamav3.modules import native_plan


def set_native(context,value):
    from exllamav3.modules import native_plan
    native_plan.enabled=value
    return dict(rank=context['rank'],enabled=value)


def rank_status(context):
    from exllamav3.modules.native_tp import diagnostics
    result=diagnostics(context)
    result['ngrams']=[];result['regions']=[]
    for top in context['modules']:
        for module in top:
            if type(module).__name__=='NGramEmbedding':
                result['ngrams'].append(dict(key=module.key,mode=module.mode,stats=module.prefetch_stats))
            for key,entry in getattr(module,'_native_regions',{}).items():
                if isinstance(entry,tuple) and len(entry)>1 and hasattr(entry[1],'replays'):
                    result['regions'].append(dict(module=module.key,specialization=str(key),replays=entry[1].replays))
    return result


class NativeControl:
    @property
    def enabled(self):return native_plan.enabled
    @enabled.setter
    def enabled(self,value):
        native_plan.enabled=value
        c=base.serving.container
        if c and c.loaded and c.model.loaded_tp:
            c.model.tp_drain_acks()
            c.model.tp_worker_dispatch_wait_multi(c.model.active_devices,set_native,(value,))


original_status=base.status
last_ranks=[]
def status():
    global last_ranks
    result=original_status();c=base.serving.container
    if c and c.loaded and c.model.loaded_tp:
        # Worker RPCs must never race inference on the same command pipes.
        if not c.active_job_ids and (not c.generator or not c.generator.jobs):
            c.model.tp_drain_acks()
            last_ranks=c.model.tp_worker_dispatch_wait_multi(c.model.active_devices,rank_status,())
        result['tp']=last_ranks
        result['ngrams']=[g for rank in last_ranks for g in rank['ngrams']]
        result['regions']=[r for rank in last_ranks for r in rank['regions']]
        result['native']={f"rank{rank['rank']}:{block['key']}":[dict(
            replays=block['graph_replays'],captures=block['graph_captures'],executions=block['executions'])]
            for rank in last_ranks for block in rank['blocks']}
    else:last_ranks=[]
    return result


base.status=status
base.native_plan=NativeControl()
if __name__=='__main__':
    import main
    main.entrypoint()
