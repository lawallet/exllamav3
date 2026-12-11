"""Run established model oracles against an extracted or installed package.

Only harnesses are staged: no source package can shadow the selected runtime.
All commands, exit codes, package origins and payload hashes are recorded.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+', required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--isolated-tuning', action='store_true',
        help='start each gate with a fresh private GEMM tuning cache for idle-GPU performance controls')
    parser.add_argument('--resume-progress', type=Path, help='Resume failed/unrun suite cases after an interrupted process')
    parser.add_argument('--test-cache-from', type=Path,
        help='clone a previous correctness run cache; never allowed for model performance gates')
    parser.add_argument('--record-worker-env', action='store_true', help='Record parent/TP reducer environment outside timed regions')
    parser.add_argument('--openmp-blocktime-ms', type=int,
        help='Explicit established OpenMP policy; actual worker policy is recorded separately')
    parser.add_argument('--performance-cache-from', type=Path,
        help='Copy exact-payload compiler and tuning artifacts for a matched policy control')
    parser.add_argument('--allow-interrupted-cache', action='store_true',
        help='Require recorded interruption evidence when reusing an unfinished control cache')
    parser.add_argument('--tp-plan-from', type=Path,
        help='Pin the model gate to an existing validated allocation for a matched diagnostic')
    parser.add_argument('--diagnostic-policy', action='append', default=[],
        choices=['EXL3_TP_DIRECT_AR=0', 'EXL3_TP_DIRECT_AR=1',
                 'EXL3_MOE_SHARED_STREAM=0', 'EXL3_MOE_SHARED_STREAM=1'],
        help='Explicit recorded performance ablation; never implied by the normal gate')
    parser.add_argument('--glm-reduce-policy', choices=['upstream', 'cpu'],
        help='Explicit GLM deployment policy; cpu selects the existing one-thread CPU helper')
    parser.add_argument('--glm-shared-stream', choices=['auto', 'main'],
        help='Explicit GLM shared-expert scheduling policy for normal deployment verification')
    parser.add_argument('--glm-single-reason',
        help='specific shared-IR check or regression requiring GLM on one GPU; never a performance target')
    a = parser.parse_args()
    if a.resume_progress:
        assert a.only == ['suite'] and a.resume_progress.is_file()
    if a.openmp_blocktime_ms is not None:
        assert a.openmp_blocktime_ms >= 0
    if a.performance_cache_from:
        assert not a.test_cache_from and not a.isolated_tuning and a.record_worker_env
        assert len(a.only) == 1 and a.only[0] in ('glm-two', 'qwen-two', 'deepseek-two')
    assert not a.allow_interrupted_cache or a.performance_cache_from
    if a.tp_plan_from:
        assert len(a.only) == 1 and a.only[0] in ('glm-two', 'qwen-two', 'deepseek-two')
    if a.diagnostic_policy:
        assert a.record_worker_env and a.performance_cache_from and a.tp_plan_from
        assert a.openmp_blocktime_ms == 0 and len(a.only) == 1
        assert a.only[0] in ('glm-two', 'qwen-two', 'deepseek-two')
        keys = [item.split('=', 1)[0] for item in a.diagnostic_policy]
        assert len(keys) == len(set(keys)), 'Duplicate diagnostic policy'
    if a.glm_reduce_policy:
        assert a.only == ['glm-two'] and a.record_worker_env and a.openmp_blocktime_ms == 0
        assert not a.diagnostic_policy, 'Deployment verification must not include diagnostic overrides'
    assert not a.glm_shared_stream or a.glm_reduce_policy
    requested = list(a.only)
    skipped = {}
    if 'glm-single' in a.only and not a.glm_single_reason:
        skipped['glm-single'] = 'GLM deployment is TP2+MTP; no shared-IR regression requires a single-GPU run'
        a.only = [name for name in a.only if name != 'glm-single']
        print('SKIP glm-single:', skipped['glm-single'], flush=True)
    if not a.only:
        parser.error('No applicable gates remain')
    package = a.package.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if a.test_cache_from:
        assert set(a.only) <= {'glm-layer', 'glm-legacy-reference', 'suite', 'slow-suite', 'cpu-flags', 'isolated-fixes', 'mla-nope', 'mla-nope-ada', 'release-contracts',
                               'qwen-cancel', 'wait-timeout'}
        shutil.copytree(a.test_cache_from/'triton', out/'triton')
        for name in a.only:
            source = a.test_cache_from/(name+'-tune.bin')
            if source.exists():
                shutil.copy2(source, out/source.name)
    (out/'selection.json').write_text(json.dumps(dict(requested=requested, selected=a.only,
        skipped=skipped, glm_single_reason=a.glm_single_reason,
        isolated_tuning=a.isolated_tuning, cloned_test_cache=str(a.test_cache_from) if a.test_cache_from else None), indent=2))
    stage = out/'harness'
    for folder in ('util', 'tests', 'eval', 'examples'):
        shutil.copytree(ROOT/folder, stage/folder,
                        ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
    if {'glm-layer', 'glm-legacy-reference'} & set(a.only):
        legacy = 'glm-legacy-reference' in a.only
        assert not legacy or len(a.only) == 1
        # The historical bespoke GLM backend requires logical 1 to be a 4090D.
        # Under the required mask it is a Blackwell. The IR backend resolves
        # participants and accepts the Pro 6000 -> 4090D split on logical 0/2.
        # Retain its full stock/IR oracle and omit only the
        # unsupported optional bespoke comparison in these staged harnesses.
        check_file = stage/'util/check_glm_native.py'
        source = check_file.read_text(encoding='utf-8')
        old_signature = 'def check(model, cache, tokenizer, prompt, steps=128):'
        old_reference = 'bespoke = three_way_reference(model, run)'
        assert source.count(old_signature) == source.count(old_reference) == 1
        source = source.replace(old_signature,
            'def check(model, cache, tokenizer, prompt, steps=128, include_bespoke=True):')
        source = source.replace(old_reference,
            'bespoke = three_way_reference(model, run) if include_bespoke else None')
        # A diagnostic reader must observe the logical residual, including a
        # deferred HC update. Materialize a private copy; do not flush or alter
        # the live stock execution, and retain exact comparisons of all fields.
        anchor = '    for block in blocks:'
        assert source.count(anchor) == 1
        source = source.replace(anchor,
            '    observations = []\n'
            '    def observed_digest(t, params, key):\n'
            '        pending = params.get("hc_pending")\n'
            '        if pending is None or pending[0] is not t:\n'
            '            return digest(t)\n'
            '        from exllamav3.modules.hyperconnections import hc_flush\n'
            '        copy = t.clone()\n'
            '        hc_flush({"hc_pending": (copy, *pending[1:])})\n'
            '        raw, settled = digest(t), digest(copy)\n'
            '        observations.append(dict(native=transformer._native_glm_enabled, key=key,\n'
            '                                 raw=raw, settled=settled))\n'
            '        assert params["hc_pending"] is pending\n'
            '        return settled\n\n'+anchor)
        for before_read, after_read in (
            ('collected[block.key] = digest(y)', 'collected[block.key] = observed_digest(y, params, block.key)'),
            ('(str(x.device), digest(x))', '(str(x.device), observed_digest(x, params, m.key + ":transfer-in"))'),
        ):
            assert source.count(before_read) == 1
            source = source.replace(before_read, after_read)
        anchor = '        if bespoke is not None and bespoke != native:'
        assert source.count(anchor) == 1
        source = source.replace(anchor,
            '        import json\n        from pathlib import Path\n'
            '        Path('+repr(str(out/'glm-layer-oracle-records.json'))+').write_text('
            'json.dumps(dict(stock=stock, bespoke=bespoke, native=native, placement=placement, deferred_observations=observations)), encoding="utf-8")\n'+anchor)
        check_file.write_text(source, encoding='utf-8')
        profile_file = stage/'util/profile_glm_decode.py'
        source = profile_file.read_text(encoding='utf-8')
        old_call = 'check(model, cache, tokenizer, prompt, steps=256)'
        assert source.count(old_call) == 1
        source = source.replace(old_call,
            f'check(model, cache, tokenizer, prompt, steps=256, include_bespoke={legacy})')
        profile_file.write_text(source, encoding='utf-8')
        (out/'glm-layer-validation-scope.json').write_text(json.dumps(dict(
            tested='stock/bespoke/native IR' if legacy else 'stock/native IR',
            steps=256, exact_logical_tensor_oracle=True,
            controlled_order_reason='Legacy backend hardcodes the Pro 6000/4090D pair at logical 0/1' if legacy else None,
            unavailable=None if legacy else 'Bespoke backend requires the 4090D at logical 1',
            visibility='2,0,1' if legacy else '2,1,0',
            layer_split_devices=[0, 1] if legacy else [0, 2], production_guards_changed=False), indent=2))
    # This CPU-only policy test deliberately loads its subject by filename to
    # avoid importing Torch. Point it at the selected payload, keeping the stage
    # free of a shadow exllamav3 package; its assertions remain unchanged.
    policy = stage/'tests/test_openmp_policy.py'
    source = policy.read_text(encoding='utf-8')
    anchor = "Path(__file__).resolve().parents[1]/'exllamav3/util/openmp.py'"
    assert source.count(anchor) == 1
    source = source.replace(anchor, 'Path('+repr(str(package/'exllamav3/util/openmp.py'))+')')
    policy.write_text(source, encoding='utf-8')
    # Keep the required mask while exercising the existing explicit cuda:0
    # single-device path. Only relax this harness's visibility assertion; neither
    # placement nor the stock/native correctness oracle changes.
    validator=stage/'util/validate_native_tp.py'
    source=validator.read_text(encoding='utf-8')
    previous="if a.single and torch.cuda.device_count() != 1:"
    assert source.count(previous)==1
    source=source.replace(previous,"if a.single and torch.cuda.device_count() < 1:")
    # Windows spawn imports this main module in each TP worker. Bootstrap there
    # too, before checkpoint handles are opened; the original utility is intact.
    source=source.replace('import sys\n','import sys\nfrom v166_test_progress import pytest_configure\npytest_configure(None)\n',1)
    anchor = "    p.add_argument('--model', required=True)"
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor+"\n    p.add_argument('--cache-bits', type=int, choices=(4, 8))")
    anchor = '    model, tokenizer = Model.from_config(cfg), Tokenizer.from_config(cfg)'
    assert source.count(anchor) == 1
    source = source.replace(anchor,
        "    from exllamav3.cache import CacheLayer_quant\n"
        "    cache_kwargs = dict(layer_type=CacheLayer_quant, k_bits=a.cache_bits, v_bits=a.cache_bits) if a.cache_bits else {}\n"+anchor)
    assert source.count('Cache(model, max_num_tokens=65536,') == 1
    assert source.count('Cache(draft, max_num_tokens=65536,') == 1
    source = source.replace('Cache(model, max_num_tokens=65536,', 'Cache(model, **cache_kwargs, max_num_tokens=65536,')
    source = source.replace('Cache(draft, max_num_tokens=65536,', 'Cache(draft, **cache_kwargs, max_num_tokens=65536,')
    # Exercise the production serial warmup, including its explicit timeout.
    begin = source.index('        # A cold rank can spend minutes compiling')
    end = source.index("        save('warmup.json'", begin)
    source = source[:begin] + (
        '        failures = model.warmup(cache=cache, max_chunk_size=256, max_batch_size=max(a.batches),\n'
        '                                max_q_len=6, long_context=True)\n'
        '        if model.loaded_tp:\n'
        '            from exllamav3.model.model_tp import WARMUP_TIMEOUT\n'
        '            model.tp_drain_acks(timeout=WARMUP_TIMEOUT)\n'
    ) + source[end:]
    if a.version.startswith('1.7.0'):
        source = source.replace('model.tp_drain_acks(timeout=WARMUP_TIMEOUT)', 'model.tp_drain_acks()')
    if a.record_worker_env:
        helper = (
            'def validation_worker_environment(context):\n'
            '    import os, torch\n'
            '    from exllamav3.util.openmp import openmp_status\n'
            '    return dict(device=context.get("device"), rank=context.get("rank"), pid=os.getpid(),\n'
            '        torch_threads=torch.get_num_threads(), openmp=openmp_status(), environment={k:v for k,v in os.environ.items()\n'
            '        if k.startswith(("EXL3_", "EXLLAMAV3_", "CUDA_VISIBLE", "TRITON_CACHE", "OMP_", "KMP_"))})\n\n\n')
        assert source.count('def main():') == 1
        source = source.replace('def main():', helper + 'def main():')
        anchor = "        memory_event('loaded and warmed')"
        assert source.count(anchor) == 1
        source = source.replace(anchor, anchor + \
            '\n        if model.loaded_tp:\n'
            '            save("worker-environment.json", model.tp_worker_dispatch_wait_multi(\n'
            '                model.active_devices + [-1], validation_worker_environment, ()))\n')
    validator.write_text(source,encoding='utf-8')
    sites = stage/'util/check_deepseek_v41_sites.py'
    source = sites.read_text(encoding='utf-8')
    old_model = 'D:/tabbyAPI/models/DeepSeek-V4.1-Flash-1017-Heretic-EXL3-1.68bpw'
    assert source.count(old_model) == 1
    sites.write_text(source.replace(old_model, 'D:/tabbyAPI/models/DeepSeek-V4.1-Flash-2.1bpw'),
                     encoding='utf-8')
    lifecycle = stage/'util/hy4_tp_lifecycle.py'
    source = lifecycle.read_text(encoding='utf-8')
    anchor = '        return cfg,model,cache,Tokenizer.from_config(cfg)'
    assert source.count(anchor) == 1
    source = source.replace(anchor,
        "        from validate_native_tp import isolate_triton_cache\n"
        "        model.tp_worker_dispatch_wait_multi(model.active_devices, isolate_triton_cache,\n"
        "                                            (str(a.output/'triton'),))\n"+anchor)
    lifecycle.write_text(source, encoding='utf-8')
    if any(name.startswith('hy4-bench-tp') for name in a.only):
        hy4 = stage/'util/hy4_native_research.py'
        source = hy4.read_text(encoding='utf-8')
        anchor = "reserve_per_device=[1,1,-1] if a.topology=='tp2' else [1,1,1]"
        assert source.count(anchor) == 1
        source = source.replace(anchor, "use_per_device=[88,88,0] if a.topology=='tp2' else [88,88,42]")
        anchor = "        ranks=model.tp_worker_dispatch_wait_multi(model.active_devices,rank_evidence,"
        assert source.count(anchor) == 1
        source = source.replace(anchor,
            "        if model.loaded_tp:\n"
            "            save(out/'tp-allocation.json', model.plan)\n"
            "            if 'candidate-extra' in out.parts:\n"
            "                reference = Path(*('baseline-extra' if p == 'candidate-extra' else p for p in out.parts))/'tp-allocation.json'\n"
            "                assert reference.exists(), 'Matched baseline TP plan is required'\n"
            "                assert json.loads(reference.read_text()) == json.loads((out/'tp-allocation.json').read_text()), 'Unmatched TP shard plan'\n"+anchor)
        anchor = 'def rank_evidence(context, cache_root=None):'
        assert source.count(anchor) == 1
        helpers = (
            'def process_cpu_snapshot():\n'
            '    import psutil\n'
            '    parent = psutil.Process()\n'
            '    result = {}\n'
            '    for process in [parent, *parent.children(recursive=True)]:\n'
            '        try:\n'
            '            value = process.cpu_times()\n'
            '            result[process.pid] = value.user + value.system\n'
            '        except psutil.NoSuchProcess:\n'
            '            pass\n'
            '    return result\n\n'
            'def reset_rank_peak(context):\n'
            '    import torch\n'
            '    torch.cuda.reset_peak_memory_stats(context["device"])\n\n')
        source = source.replace(anchor, helpers+anchor)
        replacements = [
            ("allocated=torch.cuda.memory_allocated(context['device']),reserved=torch.cuda.memory_reserved(context['device']))",
             "allocated=torch.cuda.memory_allocated(context['device']),reserved=torch.cuda.memory_reserved(context['device']),peak=torch.cuda.max_memory_allocated(context['device']))"),
            ('            start_ns=time.time_ns()',
             '            if model.loaded_tp: model.tp_worker_dispatch_wait_multi(model.active_devices,reset_rank_peak,())\n'
             '            cpu_tree_before=process_cpu_snapshot()\n            start_ns=time.time_ns()'),
            ('                elapsed=time.perf_counter()-start;cpu_elapsed=time.process_time()-cpu',
             '                elapsed=time.perf_counter()-start;cpu_elapsed=time.process_time()-cpu\n'
             '                cpu_tree_after=process_cpu_snapshot()'),
            ('wall_s=elapsed,cpu_s=cpu_elapsed,jobs=rows',
             'wall_s=elapsed,cpu_s=cpu_elapsed,cpu_tree_s=sum(cpu_tree_after[p]-v for p,v in cpu_tree_before.items() if p in cpu_tree_after),cpu_tree_before=cpu_tree_before,cpu_tree_after=cpu_tree_after,jobs=rows'),
        ]
        for anchor, replacement in replacements:
            assert source.count(anchor) == 1, anchor
            source = source.replace(anchor, replacement)
        compile(source, str(hy4), 'exec')
        hy4.write_text(source, encoding='utf-8')
    if a.version.startswith(('1.7.0', '1.7.2')):
        mgemm = stage/'tests/test_mgemm_variable_width.py'
        source = mgemm.read_text(encoding='utf-8')
        assert source.count('(1,2,3,4,5,6,7,-1)') == 2
        source = source.replace('(1,2,3,4,5,6,7,-1)', '(1,2,3,4,5,6,7,8,9,-1)')
        source = source.replace('(1,2,4,5,12,17,33,49,65)', '(1,2,4,5,12,17,33,49,65,80,96,112,128,144)')
        source = source.replace('(1,5,17,33,49,65)', '(1,5,17,33,49,65,80,96,112,128,144)')
        mgemm.write_text(source, encoding='utf-8')
    if any(name.startswith('nemotron-') for name in a.only):
        validator = stage/'util/validate_native_moe.py'
        source = validator.read_text(encoding='utf-8')
        old = "('EXL3_NATIVE_PLAN', 'EXL3_NATIVE_QWEN_BLOCK', 'EXL3_NATIVE_GLM_BLOCK')"
        assert source.count(old) == 1
        source = source.replace(old, "('EXL3_NATIVE_QWEN_BLOCK', 'EXL3_NATIVE_GLM_BLOCK')")
        source = source.replace('    import torch\n',
            "    assert os.environ.get('EXL3_NATIVE_PLAN') == '1'\n    import torch\n", 1)
        source = source.replace('from exllamav3.modules import native_moe',
                                'from exllamav3.modules import native_moe, native_plan\n    assert native_plan.enabled', 1)
        anchor = '        cache_capacity=capacity, loaded_allocated=torch.cuda.memory_allocated(),'
        assert source.count(anchor) == 1
        source = source.replace(anchor,
            "        native_plan_enabled=native_plan.enabled,\n"
            "        environment={k:v for k,v in os.environ.items() if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'PYTHON', 'TORCH_', 'OMP_', 'KMP_'))},\n" + anchor)
        compile(source, str(validator), 'exec')
        validator.write_text(source, encoding='utf-8')
    (stage/'doc').mkdir()
    for p in (ROOT/'doc').glob('*prompt.txt'):
        shutil.copy2(p, stage/'doc'/p.name)
    shutil.copy2(ROOT/'pyproject.toml', stage/'pyproject.toml')
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}
    env['EXLLAMAV3_TUNE_CACHE'] = os.environ.get('EXLLAMAV3_TUNE_CACHE', str(out/'tuning.bin'))
    env.update(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_WDDM_MEMORY='1', EXL3_TP_REDUCE_THREADS='1', EXL3_NGRAM_STREAM='1', EXL3_NATIVE_PLAN='0',
               EXL3_NATIVE_QWEN_BLOCK='0', EXL3_NATIVE_GLM_BLOCK='0', EXL3_NATIVE_MOE_ASSIGN='0')
    env['PYTHONPATH'] = os.pathsep.join(map(str, [package, stage/'util', stage/'tests',
        ROOT/'native-results/v1.6.5-integration/test-deps']))
    def payload():
        files = list((package/'exllamav3').rglob('*.py')) + list(package.glob('exllamav3_ext*.pyd'))
        return {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    before = payload()
    if a.performance_cache_from:
        seed = a.performance_cache_from.resolve()
        seed_inputs = seed/'inputs.json'
        assert json.loads(seed_inputs.read_text())['hashes'] == before, 'Performance seed payload mismatch'
        shutil.copytree(seed/'triton', out/'triton')
        if a.allow_interrupted_cache:
            assert not (seed/'runs.json').exists() and not (seed/'passed.json').exists()
            run = json.loads((seed/'interruption.json').read_text())
            assert not run['completed']
        else:
            run, = [r for r in json.loads((seed/'runs.json').read_text()) if r['name'] == a.only[0]]
            assert run['returncode'] == 0
        tuning = Path(run['tuning_cache'])
        data = tuning.read_bytes()
        assert hashlib.sha256(data).hexdigest() == run['tuning_sha256']
        import struct
        assert struct.unpack('<8sII', data[:16]) == (b'EX3ATUNE', 1, 32) and (len(data)-16) % 32 == 0
        shutil.copy2(tuning, out/(a.only[0]+'-tune.bin'))
        (out/'performance-cache-provenance.json').write_text(json.dumps(dict(
            source=str(seed), exact_payload_match=True,
            source_input_sha256=hashlib.sha256(seed_inputs.read_bytes()).hexdigest(),
            tuning_sha256=run['tuning_sha256'], source_complete=not a.allow_interrupted_cache,
            purpose='matched policy control'), indent=2))
    if a.test_cache_from:
        assert json.loads((a.test_cache_from/'inputs.json').read_text())['hashes'] == before, 'Compiler cache source payload mismatch'
    # Reuse only compiler artifacts from this exact, already-validated payload
    # for the correctness matrix. Matched performance jobs are deliberately
    # absent: their cache/warmup procedure is part of the measurement contract.
    correctness_models = {
        'glm-layer', 'glm-legacy-reference', 'glm-two', 'glm-three', 'qwen-single', 'qwen-two', 'qwen-three',
        'deepseek-two', 'deepseek-three', 'gemma-single', 'gemma-two', 'gemma-three',
        'devstral-single', 'devstral-two', 'devstral-three', 'qwen-two-cacheq8',
        'devstral-single-cacheq4', 'hy4-lifecycle-tp2', 'hy4-lifecycle-tp3',
        'hy4-oracles-tp2', 'hy4-oracles-tp3',
    }
    evidence = ROOT/'native-results/v1.7.2-integration'
    seeds = [evidence/'candidate-original-controls', evidence/'candidate-extra/tp2-controls',
             *sorted((evidence/'gates').glob('*'))]
    if not a.test_cache_from and not a.performance_cache_from and not a.isolated_tuning and set(a.only) <= correctness_models:
        reused = []
        for seed in seeds:
            if not (seed/'passed.json').exists() or not (seed/'triton').is_dir():
                continue
            seed_proof = (seed/'inputs.json').read_bytes()
            if json.loads(seed_proof)['hashes'] != before:
                continue
            # Source/options, compiler version and GPU architecture are in the
            # key. Keep each destination private and fill only missing keys;
            # completed runs are immutable and never written through this copy.
            for namespace in (seed/'triton').iterdir():
                if not namespace.is_dir():
                    continue
                destination = out/'triton'/namespace.name
                destination.mkdir(parents=True, exist_ok=True)
                for artifact in namespace.iterdir():
                    target = destination/artifact.name
                    if target.exists():
                        continue
                    if artifact.is_dir():
                        shutil.copytree(artifact, target)
                    else:
                        shutil.copy2(artifact, target)
            reused.append(dict(source=str(seed/'triton'),
                source_payload_proof_sha256=hashlib.sha256(seed_proof).hexdigest()))
        if reused:
            (out/'compiler-cache-provenance.json').write_text(json.dumps(dict(
                sources=reused, exact_payload_match=True,
                purpose='correctness-only model gate', performance_claims=False), indent=2))
    probe = subprocess.run([sys.executable, '-c',
        "import json,exllamav3,torch; from exllamav3.ext import exllamav3_ext as e; "
        "from exllamav3.version import __version__ as v; "
        "print(json.dumps(dict(package=exllamav3.__file__,extension=e.__file__,version=v,torch=torch.__version__)))"],
        cwd=stage, env=env, capture_output=True, text=True, check=True)
    origins = json.loads(probe.stdout)
    assert Path(origins['package']).is_relative_to(package), origins
    assert Path(origins['extension']).parent == package, origins
    assert origins['version'] == a.version, origins
    (out/'inputs.json').write_text(json.dumps(dict(origins=origins, hashes=before), indent=2))
    models = dict(glm='GLM-5.3-Flash-Uncensored-EXL3-3.05bpw',
        qwen='Qwen3.8-Flash-Next-Uncensored-exl3-4bpw',
        deepseek='turboderp_DeepSeek-V4-Flash-0731-exl3_3.04bpw',
        gemma='turboderp_gemma-4-31b-it-exl3_6.00bpw',
        devstral='turboderp_Devstral-2-123B-Instruct-2512-exl3_4.00bpw')
    jobs = {}
    jobs['glm-layer'] = (['util/profile_glm_decode.py', '--model',
        str(Path('D:/tabbyAPI/models')/models['glm']), '--package-dir', str(package),
        '--output', str(out/'glm-layer'), '--split', '90', '0', '44',
        '--smoke', '--ab', '--tokens', '32', '--runs', '1', '--profile-tokens', '4'], '2,1,0')
    legacy_cmd = list(jobs['glm-layer'][0])
    legacy_cmd[legacy_cmd.index('--output')+1] = str(out/'glm-legacy-reference')
    split = legacy_cmd.index('--split')+1
    legacy_cmd[split:split+3] = ['90', '44', '0']
    jobs['glm-legacy-reference'] = (legacy_cmd, '2,0,1')
    for device in range(3):
        name = f'mgemm-{device}'
        jobs[name] = (['tests/test_mgemm_variable_width.py', '--extension-dir', str(package),
                      '--device', f'cuda:{device}', '--output', str(out/(name+'.json'))], '2,1,0')
    for ranks in (2, 3):
        name = f'hy4-lifecycle-tp{ranks}'
        jobs[name] = (['util/hy4_tp_lifecycle.py', '--package', str(package), '--ranks', str(ranks),
                      '--output', str(out/name)], '2,1,0')
        name = f'hy4-bench-tp{ranks}'
        jobs[name] = (['util/hy4_tp_research.py', 'run', '--package', str(package),
                      '--topology', f'tp{ranks}', '--native', '--production',
                      '--independent-prefixes',
                      '--capacity', '200192', '--spec',
                      str(ROOT/'native-results/v1.7.0-integration/hy4-tp-spec.json'),
                      '--output', str(out/name)], '2,1,0')
        name = f'hy4-oracles-tp{ranks}'
        jobs[name] = (['util/hy4_tp_research.py', 'run', '--package', str(package),
                      '--topology', f'tp{ranks}', '--native', '--production', '--oracles',
                      '--spec', str(ROOT/'native-results/hy4-tp/production-oracle-spec.json'),
                      '--output', str(out/name)], '2,1,0')
    for name, script in [('glm-sites', 'check_native_plan_primitives'),
                         ('deepseek-sites', 'check_deepseek_plan_sites'),
                         ('gemma-sites', 'check_gemma4_v2_sites')]:
        jobs[name] = ([f'util/{script}.py', '--extension-dir', str(package),
                      '--output', str(out/name)], '2,1,0')
    for model, folder in models.items():
        for topology, devices in [('single','2'), ('two','2,1'), ('three','2,1,0')]:
            name = f'{model}-{topology}'
            script = 'validate_native_graphs' if model == 'glm' and topology != 'single' else 'validate_native_tp'
            cmd = [f'util/{script}.py', '--model', str(Path('D:/tabbyAPI/models')/folder),
                   '--extension-dir', str(package), '--output', str(out/name),
                   '--batches', '1', '2', '3', '4', '--steps', '8', '--runs', '3', '--generator']
            if topology == 'single':
                cmd += ['--single', '--single-parity']
                if model == 'glm': cmd[cmd.index('--runs')+1] = '0'
                if model == 'qwen': cmd += ['--allow-host-ngram-baseline']
            if model in ('qwen','glm','deepseek'): cmd += ['--mtp']
            if model == 'gemma' or (model == 'glm' and topology == 'two'): cmd += ['--reload']
            if model == 'qwen' and topology == 'two': cmd += ['--generator-bench']
            if topology != 'single':
                cmd += ['--triton-cache-root', str(out/'triton'), '--tp-devices',
                        *(['0', '1'] if topology == 'two' else ['0', '1', '2'])]
            jobs[name] = (cmd, devices)
    for original, bits in [('qwen-two', 8), ('devstral-single', 4)]:
        name = original+f'-cacheq{bits}'
        cmd, devices = jobs[original]
        cmd = list(cmd)
        cmd[cmd.index('--output')+1] = str(out/name)
        cmd += ['--cache-bits', str(bits)]
        jobs[name] = (cmd, devices)
    # Large GLM/DeepSeek checkpoints need multiple devices. Keep the mask and
    # select explicit ranks, allowing three-rank validation if another service
    # occupies part of the second 96-GB GPU.
    for model in ('glm','deepseek'):
        for ranks in (2,3):
            name=model+f'-shared-tp{ranks}'
            jobs[name]=(['util/validate_native_tp.py','--model',str(Path('D:/tabbyAPI/models')/models[model]),
                '--extension-dir',str(package),'--output',str(out/name),'--tp-devices',*[str(i) for i in range(ranks)],
                '--batches','1','2','3','4','--steps','8','--runs','0','--generator','--mtp',
                '--triton-cache-root',str(out/'triton')], '2,1,0')
    qwen_repeat = list(jobs['qwen-two'][0])
    qwen_repeat[qwen_repeat.index('--output')+1] = str(out/'qwen-repeat')
    qwen_repeat[qwen_repeat.index('--runs')+1] = '0'
    qwen_repeat += ['--generator-bench-runs', '5']
    jobs['qwen-repeat'] = (qwen_repeat, '2,1')
    jobs['glm-bench'] = (['util/profile_final_ir.py', '--model', str(Path('D:/tabbyAPI/models')/models['glm']),
        '--extension-dir', str(package), '--package-root', str(package),
        '--output', str(out/'glm-bench'), '--modes', 'stock', 'native', 'graphs',
        '--mtp', '--lengths', '128', '1024', '--runs', '3', '--warm-longest',
        '--triton-cache-root', str(out/'triton'), '--tp-devices', '0', '1'], '2,1')
    glm_three = list(jobs['glm-bench'][0])
    glm_three[glm_three.index('--output') + 1] = str(out/'glm-bench-three')
    glm_three.append('2')
    jobs['glm-bench-three'] = (glm_three, '2,1,0')
    for phase in ('validate','bench'):
        name = 'nemotron-'+phase
        cmd = ['util/validate_native_moe.py', '--model', 'D:/tabbyAPI/models/Nemotron-3.5-Super-VL-4.23bpw',
            '--output', str(out/name), '--phase', phase,
            '--tune-from', str(ROOT/'native-results/nemotron-moe-performance/long-cuda/final-tune.bin'),
            '--repeats', '1' if phase == 'validate' else '3', '--tokens', '128']
        if phase == 'validate': cmd += ['--reload']
        else: cmd += ['--contexts', '0,4096,16384', '--batches', '1,3,4', '--rounds', '48']
        jobs[name] = (cmd, '2')
    # Repeat the ineligible B1 control with a longer steady-state window when
    # short samples vary. Keep this separate from the original benchmark data.
    jobs['nemotron-control'] = (['util/validate_native_moe.py', '--model',
        'D:/tabbyAPI/models/Nemotron-3.5-Super-VL-4.23bpw',
        '--output', str(out/'nemotron-control'), '--phase', 'bench',
        '--tune-from', str(ROOT/'native-results/nemotron-moe-performance/long-cuda/final-tune.bin'),
        '--contexts', '16384', '--batches', '1', '--repeats', '3',
        '--warmup', '128', '--rounds', '256'], '2')
    short_control = list(jobs['nemotron-control'][0])
    for flag, value in [('--output', str(out/'nemotron-short-control')), ('--contexts', '0')]:
        short_control[short_control.index(flag)+1] = value
    jobs['nemotron-short-control'] = (short_control, '2')
    batch_control = list(jobs['nemotron-control'][0])
    for flag, value in [('--output', str(out/'nemotron-batch-control')), ('--contexts', '0'),
                        ('--batches', '4'), ('--warmup', '64'), ('--rounds', '128')]:
        batch_control[batch_control.index(flag)+1] = value
    jobs['nemotron-batch-control'] = (batch_control, '2')
    jobs['installed-regression'] = (['-m','pytest',
        *[str(p.relative_to(stage)) for p in (stage/'tests').glob('test_native*.py')],
        'tests/kernels/moe', 'tests/modules/moe', 'tests/kernels/hyperconnections', 'tests/kernels/norm',
        'tests/kernels/recurrent', 'tests/generator/test_failure_containment.py',
        '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'installed-regression.xml')], '2,1,0')
    jobs['hy4-primitives'] = (['-m','pytest','tests/test_native_identity_hc.py','tests/test_native_captured_region.py',
        'tests/test_native_hy4_selection.py',
        '-q','-p','util.v166_test_progress','--tb=short','--junitxml='+str(out/'hy4-primitives.xml')], '2,1,0')
    jobs['hy4-tp-contracts'] = (['-m','pytest','tests/test_native_hy4_tp_contracts.py',
        'tests/test_native_region_resources.py','tests/test_native_prepared_moe_storage.py',
        'tests/tp/test_tp_export_mla.py',
        '-q','-p','util.v166_test_progress','--tb=short','--junitxml='+str(out/'hy4-tp-contracts.xml')], '2,1,0')
    for name, extra in [('suite', []), ('slow-suite', ['--slow', '-m', 'slow']),
                        ('cpu-flags', ['--slow', '-m', 'cpu_flags'])]:
        jobs[name] = (['-m', 'pytest', 'tests', *extra, '-q', '-p', 'util.v166_test_progress',
                      '--tb=short', '--junitxml='+str(out/(name+'.xml'))], '2,1,0')
    jobs['release-contracts'] = (['-m', 'pytest', 'tests/test_v170_compatibility.py',
        'tests/kernels/quant/test_int8_prefill.py', '-q', '-p', 'util.v166_test_progress',
        '--tb=short', '--junitxml='+str(out/'release-contracts.xml')], '2,1,0')
    jobs['isolated-fixes'] = (['-m', 'pytest', 'tests/modules/moe/test_grouped_dispatch_once.py',
        'tests/test_native_tp.py', 'tests/test_openmp_policy.py', '-q', '-p', 'util.v166_test_progress',
        '--tb=short', '--junitxml='+str(out/'isolated-fixes.xml')], '2,1,0')
    jobs['mla-nope'] = (['-m', 'pytest',
        'tests/modules/mla/test_mla.py::test_mla_nope_decode_matches_prefill',
        'tests/modules/mla/test_mla.py::test_mla_int8_prefill_keeps_attention_inputs_precise',
        '-q', '-p', 'util.v166_test_progress', '--tb=short',
        '--junitxml='+str(out/'mla-nope.xml')], '2,1,0')
    mla_ada = list(jobs['mla-nope'][0])
    mla_ada[mla_ada.index('--junitxml='+str(out/'mla-nope.xml'))] = '--junitxml='+str(out/'mla-nope-ada.xml')
    jobs['mla-nope-ada'] = (mla_ada+['--device', 'cuda:2'], '2,1,0')
    jobs['int8-ada'] = (['-m', 'pytest', 'tests/kernels/quant/test_int8_prefill.py',
        '--device', 'cuda:2', '-q', '-p', 'util.v166_test_progress',
        '--tb=short', '--junitxml='+str(out/'int8-ada.xml')], '2,1,0')
    for mode in ('eager', 'graphs'):
        name = 'ds41-sites-'+mode
        jobs[name] = (['util/check_deepseek_v41_sites.py', '--extension-dir', str(package),
                      '--output', str(out/(name+'.json')), *(['--graphs'] if mode=='graphs' else [])],
                      '2,1,0')
    # Exercise the new upstream cancellation checkpoint contract with the
    # locally available recurrent Qwen model, independently of the default
    # registry's unavailable small checkpoint.
    registry = out/'recurrent-model.yaml'
    registry.write_text('models:\n  recurrent:\n    path: '+
        (Path('D:/tabbyAPI/models')/models['qwen']).as_posix()+'\n')
    jobs['qwen-cancel'] = (['-m', 'pytest',
        'tests/generator/test_cancel_prefill_checkpoint.py', '--models', str(registry),
        '-q', '--tb=short', '--junitxml='+str(out/'qwen-cancel.xml')], '2')
    jobs['wait-timeout'] = (['-m', 'pytest',
        'tests/kernels/moe_cpu_host/test_moe_flags.py::test_kernel_wait_timeout_sets_abort',
        '--slow', '-q', '-p', 'util.v166_test_progress', '--tb=short',
        '--junitxml='+str(out/'wait-timeout.xml')], '2')
    jobs['v172-contracts'] = (['-m', 'pytest', 'tests/test_v172_compatibility.py', 'tests/generator/test_prefill_scheduling.py', 'tests/generator/test_failure_containment.py', 'tests/cache/test_disk_cache.py::test_unreadable_checkpoint_falls_back_to_a_lower_one', 'tests/modules/draft/test_dflash2.py::test_tp_target_is_supported_during_attach', 'tests/test_native_upstream_residual.py', 'tests/test_native_hy4_tp_contracts.py', 'tests/tp/test_tp_export_mla.py', 'tests/modules/moe/test_grouped_dispatch_once.py', 'tests/kernels/hyperconnections/test_attn_res.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-contracts.xml')], '2,1,0')
    jobs['v172-cpu-fixtures'] = (['-m', 'pytest', 'tests/cache/test_disk_cache.py::test_unreadable_checkpoint_falls_back_to_a_lower_one', 'tests/modules/draft/test_dflash2.py::test_tp_target_is_supported_during_attach', 'tests/generator/test_prefill_scheduling.py', 'tests/generator/test_failure_containment.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-cpu-fixtures.xml')], '2,1,0')
    jobs['v172-fixture-final'] = (['-m', 'pytest',
        'tests/moe_cpu/test_tier_dispatch.py',
        'tests/test_native_deepseek_guard.py::TestDeepseek::test_registered_dispatch_keeps_exports_and_propagates_stage_errors',
        'tests/test_native_devstral_guard.py::TestDevstral::test_export_before_scale_and_residual_param',
        'tests/test_native_gemma_guard.py::TestGemma::test_export_before_scale_and_residual_param',
        'tests/test_native_laguna_guard.py::TestLaguna::test_export_before_scale_and_residual_param',
        'tests/test_v170_compatibility.py::test_generated_page_completes_another_jobs_pending_prefill',
        '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-fixture-final.xml')], '2,1,0')
    if 'skip-audit' in a.only:
        summary = json.loads((ROOT/'native-results/v1.7.2-integration/pre-skip-audit-summary.json').read_text())
        cases = out/'skip-audit-cases.txt'
        cases.write_text('\n'.join(summary['skipped']), encoding='utf-8')
        jobs['skip-audit'] = (['-m', 'pytest', '@'+str(cases), '--slow', '-q', '-rs', '-p', 'util.v166_test_progress',
            '--tb=short', '--junitxml='+str(out/'skip-audit.xml')], '2,1,0')
    jobs['v172-gr-ranks'] = (['-m', 'pytest', 'tests/test_v172_gr_rank_consistency.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-gr-ranks.xml')], '2,1,0')
    jobs['v172-gr-integration'] = (['-m', 'pytest', 'tests/test_v172_gr_rank_consistency.py', 'tests/test_native_gr_projection.py', 'tests/test_native_tp.py', 'tests/modules/hyperconnections/test_gated_residual.py', 'tests/kernels/hyperconnections/test_hc_mix_fused.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-gr-integration.xml')], '2,1,0')
    jobs['v172-devstral-contracts'] = (['-m', 'pytest', 'tests/kernels/tp/test_tp_direct_ar.py', 'tests/test_native_tp_trace_observer.py', 'tests/test_native_tp.py', 'tests/test_native_devstral_guard.py', 'tests/test_native_upstream_residual.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-devstral-contracts.xml')], '2,1,0')
    unknown = set(a.only) - jobs.keys()
    if unknown: parser.error(f'Unknown gates: {unknown}')
    runs = []
    for name in a.only:
        cmd, devices = jobs[name]
        if cmd[0].endswith('.py'):
            cmd=['util/hy4_gate_entry.py',*cmd]
        print('START', name, flush=True)
        start = time.monotonic()
        job_env = dict(env, CUDA_VISIBLE_DEVICES='2,1,0',
                       TRITON_CACHE_DIR=str(out/'triton'/'parent'),
                       EXL3_TEST_PROGRESS=str(out/(name+'-progress.jsonl')))
        if name in ('glm-layer', 'glm-legacy-reference'):
            job_env['EXL3_NATIVE_PLAN'] = '1'
        if name == 'glm-legacy-reference':
            # The user's prompt allows a controlled ordering exception when a
            # specific test requires it. Only this historical comparison uses
            # that exception; production and all other gates retain 2,1,0.
            job_env['CUDA_VISIBLE_DEVICES'] = '2,0,1'
        if a.resume_progress:
            job_env['EXL3_TEST_RESUME'] = str(a.resume_progress.resolve())
        if cmd[0] == 'util/hy4_gate_entry.py':
            job_env['EXL3_NATIVE_PLAN'] = '1'
        if a.openmp_blocktime_ms is not None:
            job_env['EXL3_OMP_BLOCKTIME_MS'] = str(a.openmp_blocktime_ms)
        if a.tp_plan_from:
            cmd = [*cmd, '--tp-plan-from', str(a.tp_plan_from.resolve())]
        for item in a.diagnostic_policy:
            key, value = item.split('=', 1)
            job_env[key] = value
        if a.glm_reduce_policy:
            job_env['EXL3_TP_DIRECT_AR'] = '0' if a.glm_reduce_policy == 'cpu' else '1'
        if a.glm_shared_stream == 'main':
            job_env['EXL3_MOE_SHARED_STREAM'] = '0'
        tune = out/(name+'-tune.bin')
        if a.isolated_tuning or a.performance_cache_from:
            job_env['EXLLAMAV3_TUNE_CACHE'] = str(tune)
        (out/(name+'-environment.json')).write_text(json.dumps({k:v for k,v in job_env.items() if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'OMP_', 'KMP_', 'PYTHON', 'TORCH_'))}, indent=2))
        tune = Path(job_env['EXLLAMAV3_TUNE_CACHE'])
        postcheck = None
        with (out/(name+'.log')).open('w', encoding='utf-8') as log:
            r = subprocess.run([sys.executable, *cmd], cwd=stage,
                env=job_env, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode == 0 and name.startswith('hy4-oracles-tp'):
                postcheck = ['util/verify_hy4_tp_oracles.py', str(out/name)]
            elif r.returncode == 0 and name.startswith('hy4-bench-tp'):
                postcheck = ['util/summarize_v170_hy4_tp.py', '--ranks', name[-1],
                    '--verify-root', str(out/name), '--spec', str(ROOT/'native-results/v1.7.0-integration/hy4-tp-spec.json')]
            if postcheck:
                r = subprocess.run([sys.executable, *postcheck],
                    cwd=stage, env=job_env, stdout=log, stderr=subprocess.STDOUT)
        effective = out/name/'environment.json'
        if name.startswith('nemotron-') and effective.exists():
            tune = Path(json.loads(effective.read_text())['environment']['EXLLAMAV3_TUNE_CACHE'])
        runs.append(dict(name=name, args=cmd, devices=job_env['CUDA_VISIBLE_DEVICES'], returncode=r.returncode,
                         postcheck=postcheck,
                         seconds=time.monotonic()-start,
                         tuning_cache=str(tune),
                         tuning_sha256=hashlib.sha256(tune.read_bytes()).hexdigest() if tune.exists() else None))
        (out/'runs.json').write_text(json.dumps(runs, indent=2))
        print('END', name, r.returncode, flush=True)
        if r.returncode: break
    assert payload() == before, 'Runtime payload changed during validation'
    passed = len(runs) == len(a.only) and all(r['returncode'] == 0 for r in runs)
    (out/('passed.json' if passed else 'failed.json')).write_text(json.dumps(runs, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
