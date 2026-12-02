"""Exact tiled top-k composition and bounded graph-owned input storage."""
import pytest
import torch
from exllamav3.modules.native_hy4_selection import merge,PoolExpansion
from exllamav3.ext import exllamav3_ext as ext

pytestmark=pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(ext,'NativeCapturedRegion'),
                            reason='Native CUDA region required')


@pytest.mark.parametrize('padded',[32,64,512])
@pytest.mark.parametrize('offset',[0,32768])
@pytest.mark.parametrize('k',[511,512])
@torch.inference_mode()
def test_exact_tile_merge_ties_padding_and_changing_live_prefix(padded,offset,k):
    cache={}
    for live in (513,777,1024):
        backing=torch.randint(-4,5,(1,1024),device='cuda:0').half()
        sc=backing[:,:live]
        ti=torch.randint(0,live,(1,padded),device='cuda:0',dtype=torch.int32)
        ti[:,padded//2:]=-1
        old=torch.randint(-3,4,(1,k),device='cuda:0').half()
        old[:,256:]=-float('inf')
        idx=torch.arange(k,device='cuda:0',dtype=torch.int32).view(1,k)
        gathered=sc.gather(1,ti.clamp_min(0).long()).masked_fill(ti<0,-float('inf'))
        expanded=torch.where(ti>=0,ti+offset,ti)
        expected,selection=torch.cat((old,gathered),dim=1).topk(k,dim=1)
        expected_indices=torch.cat((idx,expanded),dim=1).gather(1,selection)
        actual,indices=merge(cache,sc,ti,old,idx,offset,k)
        assert torch.equal(actual,expected) and torch.equal(indices,expected_indices)
    assert len(cache)==1
    region=next(iter(cache.values()))[1]
    assert region.replays==3
    with pytest.raises(RuntimeError,match='incompatible input'):
        merge(cache,sc.float(),ti,old,idx,offset,k)


@torch.inference_mode()
def test_tile_merge_rejects_unallocated_stride_tail():
    backing=torch.empty((1,1024),device='cuda:0',dtype=torch.half)
    sc=backing[:,16:32]
    ti=torch.zeros((1,32),device='cuda:0',dtype=torch.int32)
    old=torch.zeros((1,512),device='cuda:0',dtype=torch.half)
    idx=torch.zeros((1,512),device='cuda:0',dtype=torch.int32)
    with pytest.raises(ValueError,match='invalid score backing'):
        merge({},sc,ti,old,idx,0,512)


@pytest.mark.parametrize('position',[0,1,2,3,8191,131075])
@pytest.mark.parametrize('width',[511,512])
@torch.inference_mode()
def test_own_pool_expansion_exact_indices_padding_and_owned_output(position,width):
    selected=torch.arange(width,device='cuda:0',dtype=torch.int32).view(1,width)
    selected[:,::7]=-1
    pools=selected[:,:511]
    expanded=(pools.unsqueeze(-1)*4+torch.arange(4,device='cuda:0',dtype=torch.int32)).flatten(1)
    expanded=torch.where(pools.unsqueeze(-1).expand(-1,-1,4).flatten(1)>=0,expanded,expanded.new_full((),-1))
    offsets=torch.arange(4,device='cuda:0');count=position%4+1
    tail=torch.where(offsets<count,position+1-count+offsets,-1).int().view(1,4)
    expected=torch.cat((expanded,tail),dim=1)
    op=PoolExpansion(selected.device)
    actual=op.run(selected,position)
    assert torch.equal(actual,expected)
    later=op.run(selected,position+1)
    assert later.data_ptr()!=actual.data_ptr() and torch.equal(actual,expected)
    assert op.replays==2


def test_own_pool_expansion_rejects_invalid_binding():
    op=PoolExpansion('cuda:0')
    selected=torch.zeros((1,512),device='cuda:0',dtype=torch.int32)
    for value,position in ((selected.long(),100),(selected[:,:510],100),
                           (selected,-1),(selected,2**31),
                           (selected.expand(2,512),100)):
        with pytest.raises(ValueError,match='incompatible input'):op.run(value,position)
    assert op.replays==0


@pytest.mark.skipif(torch.cuda.device_count()<3,reason='Secondary CUDA device required')
def test_own_pool_expansion_guards_and_restores_launch_device():
    previous=torch.cuda.current_device()
    selected=torch.arange(511,device='cuda:2',dtype=torch.int32).view(1,511)
    actual=PoolExpansion(selected.device).run(selected,8195)
    expected=torch.cat((torch.arange(2044,device='cuda:2',dtype=torch.int32),
                        torch.arange(8192,8196,device='cuda:2',dtype=torch.int32))).view(1,2048)
    assert torch.equal(actual,expected)
    assert torch.cuda.current_device()==previous
