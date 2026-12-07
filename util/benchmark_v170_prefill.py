"""Matched dense linear prefill controls; synthetic weights, not model throughput."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--devices', type=int, nargs='+', default=[0, 2])
    a = p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,1,0'
    package = a.package.resolve()
    sys.path.insert(0, str(package))
    import torch
    import exllamav3
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant import exl3 as quant
    assert Path(exllamav3.__file__).parent == package/'exllamav3'
    assert Path(ext.__file__).parent == package
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    def save():
        (a.output/'results.json').write_text(json.dumps(dict(
            package=exllamav3.__file__, extension=ext.__file__,
            extension_sha256=hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest(),
            visibility=os.environ['CUDA_VISIBLE_DEVICES'], rows=rows), indent=2))
    modes = [0, 1, 2] if hasattr(quant, 'int8_prefill_mode') else [0]
    with torch.inference_mode():
        for device in a.devices:
            torch.cuda.set_device(device)
            for m, k, n in [(512, 4096, 4096), (2048, 4096, 14336), (2048, 14336, 4096)]:
                torch.manual_seed(170)
                trellis = torch.randint(-32768, 32768, (k//16, n//16, 64), dtype=torch.int16, device=device)
                suh = (torch.randint(0, 2, (k,), device=device) * 2 - 1).half()
                svh = (torch.randint(0, 2, (n,), device=device) * 2 - 1).half()
                layer = quant.LinearEXL3(config=None, in_features=k, out_features=n,
                                        suh=suh, svh=svh, trellis=trellis,
                                        mul1=torch.tensor(1, dtype=torch.int32))
                x = torch.randn(m, k, dtype=torch.half, device=device) * .5
                reference = None
                for mode in modes:
                    if hasattr(quant, 'int8_prefill_mode'):
                        quant.int8_prefill_mode = mode
                    for _ in range(5):
                        y = layer.reconstruct_hgemm(x, torch.half)
                    torch.cuda.synchronize()
                    if mode == 0:
                        reference = y.clone()
                    error = ((y.float()-reference.float()).square().mean().sqrt() /
                             reference.float().square().mean().sqrt()).item()
                    # The unchanged upstream INT8 integration test's tolerance.
                    assert error < .015, (device, m, k, n, mode, error)
                    torch.cuda.reset_peak_memory_stats(device)
                    samples = []
                    host = []
                    for _ in range(5):
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        start.record()
                        for _ in range(10):
                            y = layer.reconstruct_hgemm(x, torch.half)
                        end.record()
                        host.append((time.perf_counter()-t)/10)
                        end.synchronize()
                        samples.append(start.elapsed_time(end)/10)
                    rows.append(dict(device=device, uuid=str(torch.cuda.get_device_properties(device).uuid),
                                     shape=[m,k,n], K=4, mode=mode, milliseconds=samples,
                                     median_ms=statistics.median(samples), host_submission_seconds=host,
                                     relative_rms=error, peak_allocated=torch.cuda.max_memory_allocated(device),
                                     allocated=torch.cuda.memory_allocated(device)))
                    save()
                    print(json.dumps(rows[-1]), flush=True)


if __name__ == '__main__':
    main()
