"""Explicit, reversible CPU-set diagnostic around the existing GLM MTP fixture.

Only the three inference/reducer calling threads are selected. Process priority,
driver threads, OpenMP thread counts, model code and GPU placement are untouched.
The original CPU-set assignment is restored by each 'default' request.
"""
import ctypes
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import benchmark_v170_mtp as fixture

_original_omp=fixture.omp
_saved=None


def cpu_sets():
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentThread.restype=kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.GetThreadSelectedCpuSets.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong),
                                             ctypes.c_ulong,ctypes.POINTER(ctypes.c_ulong)]
    kernel.SetThreadSelectedCpuSets.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong]
    kernel.GetSystemCpuSetInformation.argtypes=[ctypes.c_void_p,ctypes.c_ulong,
                                               ctypes.POINTER(ctypes.c_ulong),ctypes.c_void_p,ctypes.c_ulong]
    thread=kernel.GetCurrentThread();count=ctypes.c_ulong()
    kernel.GetThreadSelectedCpuSets(thread,None,0,ctypes.byref(count))
    values=(ctypes.c_ulong*count.value)()
    if not kernel.GetThreadSelectedCpuSets(thread,values,count.value,ctypes.byref(count)):
        raise ctypes.WinError(ctypes.get_last_error())
    size=ctypes.c_ulong();process=kernel.GetCurrentProcess()
    kernel.GetSystemCpuSetInformation(None,0,ctypes.byref(size),process,0)
    buffer=ctypes.create_string_buffer(size.value)
    if not kernel.GetSystemCpuSetInformation(buffer,size.value,ctypes.byref(size),process,0):
        raise ctypes.WinError(ctypes.get_last_error())
    topology=[];offset=0
    while offset<size.value:
        length,kind=struct.unpack_from('<II',buffer,offset)
        assert length>=8 and offset+length<=size.value
        if kind==0:
            ident,group,lp,core,cache,numa,efficiency,flags=struct.unpack_from('<IHBBBBBB',buffer,offset+8)
            topology.append(dict(id=ident,group=group,lp=lp,core=core,cache=cache,numa=numa,
                                 efficiency=efficiency,flags=flags))
        offset+=length
    return kernel,thread,list(values),topology


def diagnostic_omp(context=None,value=0):
    global _saved
    assert isinstance(value,dict) and value['milliseconds']==0
    mode=value['placement'];assert mode in ('default','separate_cores')
    kernel,thread,original,topology=cpu_sets()
    before=fixture.windows_thread_status()
    if _saved is None:_saved=(original,before['affinity_group'])
    if mode=='default':selected=_saved[0];target=None
    else:
        role=context['device'] if context else 'parent'
        lp={'parent':16,1:20,-1:24}[role]
        target=next(t for t in topology if t['group']==_saved[1] and t['lp']==lp)
        assert not target['flags'] & 2 or target['flags'] & 4, 'CPU set reserved by another process'
        selected=[target['id']]
    values=(ctypes.c_ulong*len(selected))(*selected) if selected else None
    if not kernel.SetThreadSelectedCpuSets(thread,values,len(selected)):
        raise ctypes.WinError(ctypes.get_last_error())
    _,_,actual,_=cpu_sets();assert actual==selected
    result=_original_omp(context,0)
    result['cpu_scheduling_experiment']=dict(mode=mode,original=_saved[0],before=original,
        selected=actual,target=target,thread_before=before)
    return result


fixture.omp=diagnostic_omp

if __name__=='__main__':
    assert '--case' in sys.argv and sys.argv[sys.argv.index('--case')+1]=='glm-tp'
    destination=Path(sys.argv[sys.argv.index('--output')+1])
    try:
        fixture.main()
    finally:
        if destination.is_dir():
            (destination/'cpu-probe-source.py').write_bytes(Path(__file__).read_bytes())
