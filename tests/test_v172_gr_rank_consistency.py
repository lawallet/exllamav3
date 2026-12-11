"""Replicated GatedResidual decode must choose rank-consistent arithmetic."""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext


@pytest.mark.parametrize('rows', [1, 2, 3, 4, 6, 8])
def test_gr_decode_identical_across_gpu_architectures(rows):
    devices = [i for i in range(torch.cuda.device_count())
               if torch.cuda.get_device_capability(i)[0] >= 8]
    if len({torch.cuda.get_device_capability(i) for i in devices}) < 2:
        pytest.skip('Requires two CUDA GPU architectures for replicated TP arithmetic')
    # The established Qwen checkpoint's exact dimensions. Generate on the CPU
    # once so neither device-local RNG nor checkpoint loading can explain a
    # mismatch in the shared stock/native primitive.
    hidden, rank, streams = 2560, 320, 4
    rng = torch.Generator().manual_seed(172)
    x = torch.randn(rows, streams, hidden, generator=rng)
    fn = (torch.randn(rank + streams, streams * hidden, generator=rng)
          / (streams * hidden) ** 0.5).half()
    up = (torch.randn(streams, hidden // 4, rank, 4, generator=rng) / rank ** 0.5).half()
    weight = (1 + .1 * torch.randn(streams * hidden, generator=rng)).half()
    reference = None
    for index in devices:
        device = torch.device('cuda', index)
        with torch.cuda.device(device), torch.inference_mode():
            dots = torch.empty(rows, rank + streams + 1, streams, device=device)
            post = torch.empty(rows, streams, device=device)
            mixed = torch.empty(rows, hidden, dtype=torch.half, device=device)
            ext.gr_mix(x.to(device), None, fn.to(device), up.to(device), weight.to(device),
                       1e-6, dots, post, mixed, deterministic=True)
            actual = post.cpu(), mixed.cpu()
        if reference is None:
            reference = actual
        else:
            for name, expected, observed in zip(('post', 'mixed'), reference, actual):
                assert torch.equal(expected, observed), (
                    rows, index, name, float((expected.float() - observed.float()).abs().max()))
