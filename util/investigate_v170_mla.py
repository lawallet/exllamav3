"""Repeat the unchanged MLA NoPE oracle with recorded seeds and prefill modes."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--modes', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--nope', type=int, default=128)
    parser.add_argument('--correct-weight-offset', action='store_true')
    parser.add_argument('--fp16-projections', nargs='+', default=[])
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,1,0'
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.package.resolve()), str(ROOT/'tests'), str(ROOT/'util'),
                   str(ROOT/'native-results/v1.6.5-integration/test-deps')]
    from v166_test_progress import pytest_configure
    pytest_configure(None)
    import torch
    torch.set_grad_enabled(False)
    import exllamav3
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant import exl3
    assert Path(exllamav3.__file__).parent == args.package.resolve()/'exllamav3'
    assert Path(ext.__file__).parent == args.package.resolve()
    if args.fp16_projections:
        original_eligible = exl3.LinearEXL3._int8_prefill_eligible
        def eligible(layer):
            return not any((layer.key or '').endswith('.'+key) for key in args.fp16_projections) and original_eligible(layer)
        exl3.LinearEXL3._int8_prefill_eligible = eligible
    if args.correct_weight_offset:
        original_igemm = exl3.LinearEXL3.reconstruct_igemm_quantized
        def corrected(layer, xq, scales, shape, dtype):
            y = original_igemm(layer, xq, scales, shape, dtype)
            # Diagnostic only: account for the difference between the INT8 bin
            # center and mul1's affine zero point, then apply normalized H128.
            correction = xq.sum(dim=1, dtype=torch.float32) * scales
            correction *= (510.5-510.2683)*(1774/262144)*(128**0.5)
            y.view(xq.shape[0], -1)[:, ::128].add_(correction[:, None]*layer.svh[None, ::128])
            return y
        exl3.LinearEXL3.reconstruct_igemm_quantized = corrected
    spec = importlib.util.spec_from_file_location('mla_oracle', ROOT/'tests/modules/mla/test_mla.py')
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    original = oracle.rel_err
    rows = []
    def save():
        (args.output/'results.json').write_text(json.dumps(dict(package=exllamav3.__file__,
            extension=ext.__file__,command=sys.argv,rows=rows), indent=2))
    for mode in args.modes:
        if hasattr(exl3, 'int8_prefill_mode'):
            exl3.int8_prefill_mode = mode
        else:
            assert mode == 0
        for seed in args.seeds:
            errors = []
            def capture(a, b):
                value = original(a, b)
                errors.append(value)
                return value
            oracle.rel_err = capture
            directory = args.output/f'mode{mode}-seed{seed}'
            directory.mkdir()
            torch.manual_seed(seed)
            row = dict(mode=mode,seed=seed,nope=args.nope,errors=errors)
            start = time.perf_counter()
            try:
                oracle.test_mla_nope_decode_matches_prefill(directory, torch.device('cuda:0'), args.nope)
                row['status'] = 'passed'
            except AssertionError as error:
                row.update(status='failed',error=str(error))
            row['seconds'] = time.perf_counter()-start
            rows.append(row)
            save()
            print(json.dumps(row), flush=True)
    return int(any(row['status']=='failed' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
