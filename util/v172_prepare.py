"""Prepare the existing release harness for v1.7.2 with explicit process settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def generate(source_name, destination, replacements):
    source = (ROOT / source_name).read_text(encoding='utf-8-sig')
    for before, after in replacements:
        assert before in source, (source_name, before)
        source = source.replace(before, after)
    (ROOT / destination).write_text(source, encoding='utf-8')

generate('util/validate_v170_runtime.py', 'util/validate_v172_runtime.py', [
    ("    parser.add_argument('--test-cache-from', type=Path,",
     "    parser.add_argument('--resume-progress', type=Path, help='Resume failed/unrun suite cases after an interrupted process')\n    parser.add_argument('--test-cache-from', type=Path,"),
    ("    requested = list(a.only)",
     "    if a.resume_progress:\n        assert a.only == ['suite'] and a.resume_progress.is_file()\n    requested = list(a.only)"),
    ("if a.version.startswith('1.7.0'):", "if a.version.startswith(('1.7.0', '1.7.2')):"),
    ("evidence = ROOT/'native-results/v1.7.0-integration'", "evidence = ROOT/'native-results/v1.7.2-integration'"),
    ("*sorted((evidence/'candidate-models').glob('*'))", "*sorted((evidence/'gates').glob('*'))"),
    ("env = dict(os.environ, CUDA_VISIBLE_DEVICES='2,1,0', EXL3_NGRAM_STREAM='1', EXL3_NATIVE_PLAN='0',",
     "env = {k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}\n    env['EXLLAMAV3_TUNE_CACHE'] = os.environ.get('EXLLAMAV3_TUNE_CACHE', str(out/'tuning.bin'))\n    env.update(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_WDDM_MEMORY='1', EXL3_TP_REDUCE_THREADS='1', EXL3_NGRAM_STREAM='1', EXL3_NATIVE_PLAN='0',"),
    ("        tune = out/(name+'-tune.bin')", "        if a.resume_progress:\n            job_env['EXL3_TEST_RESUME'] = str(a.resume_progress.resolve())\n        if cmd[0] == 'util/hy4_gate_entry.py':\n            job_env['EXL3_NATIVE_PLAN'] = '1'\n        tune = out/(name+'-tune.bin')"),
    ("        postcheck = None", "        (out/(name+'-environment.json')).write_text(json.dumps({k:v for k,v in job_env.items() if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'OMP_', 'KMP_', 'PYTHON', 'TORCH_'))}, indent=2))\n        postcheck = None"),
    ("        postcheck = None", "        tune = Path(job_env['EXLLAMAV3_TUNE_CACHE'])\n        postcheck = None"),
    ("tuning_cache=str(tune) if a.isolated_tuning else None", "tuning_cache=str(tune)"),
    ("    unknown = set(a.only) - jobs.keys()", "    jobs['v172-contracts'] = (['-m', 'pytest', 'tests/test_v172_compatibility.py', 'tests/generator/test_prefill_scheduling.py', 'tests/generator/test_failure_containment.py', 'tests/cache/test_disk_cache.py::test_unreadable_checkpoint_falls_back_to_a_lower_one', 'tests/modules/draft/test_dflash2.py::test_tp_target_is_supported_during_attach', 'tests/test_native_upstream_residual.py', 'tests/test_native_hy4_tp_contracts.py', 'tests/tp/test_tp_export_mla.py', 'tests/modules/moe/test_grouped_dispatch_once.py', 'tests/kernels/hyperconnections/test_attn_res.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-contracts.xml')], '2,1,0')\n    jobs['v172-cpu-fixtures'] = (['-m', 'pytest', 'tests/cache/test_disk_cache.py::test_unreadable_checkpoint_falls_back_to_a_lower_one', 'tests/modules/draft/test_dflash2.py::test_tp_target_is_supported_during_attach', 'tests/generator/test_prefill_scheduling.py', 'tests/generator/test_failure_containment.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-cpu-fixtures.xml')], '2,1,0')\n    unknown = set(a.only) - jobs.keys()"),
])
generate('util/validate_v172_runtime.py', 'util/validate_v172_runtime.py', [
    ("    parser.add_argument('--glm-single-reason',",
     "    parser.add_argument('--record-worker-env', action='store_true', help='Record parent/TP reducer environment outside timed regions')\n"
     "    parser.add_argument('--glm-single-reason',"),
    ("    validator.write_text(source,encoding='utf-8')",
     "    # Exercise the production serial warmup, including its explicit timeout.\n"
     "    begin = source.index('        # A cold rank can spend minutes compiling')\n"
     "    end = source.index(\"        save('warmup.json'\", begin)\n"
     "    source = source[:begin] + (\n"
     "        '        failures = model.warmup(cache=cache, max_chunk_size=256, max_batch_size=max(a.batches),\\n'\n"
     "        '                                max_q_len=6, long_context=True)\\n'\n"
     "        '        if model.loaded_tp:\\n'\n"
     "        '            from exllamav3.model.model_tp import WARMUP_TIMEOUT\\n'\n"
     "        '            model.tp_drain_acks(timeout=WARMUP_TIMEOUT)\\n'\n"
     "    ) + source[end:]\n"
     "    if a.version.startswith('1.7.0'):\n"
     "        source = source.replace('model.tp_drain_acks(timeout=WARMUP_TIMEOUT)', 'model.tp_drain_acks()')\n"
     "    if a.record_worker_env:\n"
     "        helper = (\n"
     "            'def validation_worker_environment(context):\\n'\n"
     "            '    import os, torch\\n'\n"
     "            '    return dict(device=context.get(\"device\"), rank=context.get(\"rank\"), pid=os.getpid(),\\n'\n"
     "            '        torch_threads=torch.get_num_threads(), environment={k:v for k,v in os.environ.items()\\n'\n"
     "            '        if k.startswith((\"EXL3_\", \"EXLLAMAV3_\", \"CUDA_VISIBLE\", \"TRITON_CACHE\", \"OMP_\", \"KMP_\"))})\\n\\n\\n')\n"
     "        assert source.count('def main():') == 1\n"
     "        source = source.replace('def main():', helper + 'def main():')\n"
     "        anchor = \"        memory_event('loaded and warmed')\"\n"
     "        assert source.count(anchor) == 1\n"
     "        source = source.replace(anchor, anchor + \\\n"
     "            '\\n        if model.loaded_tp:\\n'\n"
     "            '            save(\"worker-environment.json\", model.tp_worker_dispatch_wait_multi(\\n'\n"
     "            '                model.active_devices + [-1], validation_worker_environment, ()))\\n')\n"
     "    validator.write_text(source,encoding='utf-8')"),
    ("    unknown = set(a.only) - jobs.keys()",
     "    jobs['v172-fixture-final'] = (['-m', 'pytest',\n"
     "        'tests/moe_cpu/test_tier_dispatch.py',\n"
     "        'tests/test_native_deepseek_guard.py::TestDeepseek::test_registered_dispatch_keeps_exports_and_propagates_stage_errors',\n"
     "        'tests/test_native_devstral_guard.py::TestDevstral::test_export_before_scale_and_residual_param',\n"
     "        'tests/test_native_gemma_guard.py::TestGemma::test_export_before_scale_and_residual_param',\n"
     "        'tests/test_native_laguna_guard.py::TestLaguna::test_export_before_scale_and_residual_param',\n"
     "        'tests/test_v170_compatibility.py::test_generated_page_completes_another_jobs_pending_prefill',\n"
     "        '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-fixture-final.xml')], '2,1,0')\n"
     "    unknown = set(a.only) - jobs.keys()"),
])

generate('util/validate_v172_runtime.py', 'util/validate_v172_runtime.py', [
    ("    unknown = set(a.only) - jobs.keys()",
     "    if 'skip-audit' in a.only:\n"
     "        summary = json.loads((ROOT/'native-results/v1.7.2-integration/pre-skip-audit-summary.json').read_text())\n"
     "        cases = out/'skip-audit-cases.txt'\n"
     "        cases.write_text('\\n'.join(summary['skipped']), encoding='utf-8')\n"
     "        jobs['skip-audit'] = (['-m', 'pytest', '@'+str(cases), '--slow', '-q', '-rs', '-p', 'util.v166_test_progress',\n"
     "            '--tb=short', '--junitxml='+str(out/'skip-audit.xml')], '2,1,0')\n"
     "    unknown = set(a.only) - jobs.keys()"),
])

generate('util/validate_v172_runtime.py', 'util/validate_v172_runtime.py', [
    ("    unknown = set(a.only) - jobs.keys()",
     "    jobs['v172-gr-ranks'] = (['-m', 'pytest', 'tests/test_v172_gr_rank_consistency.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-gr-ranks.xml')], '2,1,0')\n"
     "    jobs['v172-gr-integration'] = (['-m', 'pytest', 'tests/test_v172_gr_rank_consistency.py', 'tests/test_native_gr_projection.py', 'tests/test_native_tp.py', 'tests/modules/hyperconnections/test_gated_residual.py', 'tests/kernels/hyperconnections/test_hc_mix_fused.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-gr-integration.xml')], '2,1,0')\n    unknown = set(a.only) - jobs.keys()"),
])

generate('util/validate_v172_runtime.py', 'util/validate_v172_runtime.py', [
    ("    unknown = set(a.only) - jobs.keys()",
     "    jobs['v172-devstral-contracts'] = (['-m', 'pytest', 'tests/kernels/tp/test_tp_direct_ar.py', 'tests/test_native_tp_trace_observer.py', 'tests/test_native_tp.py', 'tests/test_native_devstral_guard.py', 'tests/test_native_upstream_residual.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-devstral-contracts.xml')], '2,1,0')\n    unknown = set(a.only) - jobs.keys()"),
])

generate('util/validate_v172_runtime.py', 'util/validate_v172_runtime.py', [
    ("    if not a.test_cache_from and set(a.only) <= correctness_models:",
     "    if not a.test_cache_from and not a.isolated_tuning and set(a.only) <= correctness_models:"),
    ("    (stage/'doc').mkdir()", """    if any(name.startswith('nemotron-') for name in a.only):
        validator = stage/'util/validate_native_moe.py'
        source = validator.read_text(encoding='utf-8')
        old = "('EXL3_NATIVE_PLAN', 'EXL3_NATIVE_QWEN_BLOCK', 'EXL3_NATIVE_GLM_BLOCK')"
        assert source.count(old) == 1
        source = source.replace(old, "('EXL3_NATIVE_QWEN_BLOCK', 'EXL3_NATIVE_GLM_BLOCK')")
        source = source.replace('    import torch\\n',
            "    assert os.environ.get('EXL3_NATIVE_PLAN') == '1'\\n    import torch\\n", 1)
        source = source.replace('from exllamav3.modules import native_moe',
                                'from exllamav3.modules import native_moe, native_plan\\n    assert native_plan.enabled', 1)
        anchor = '        cache_capacity=capacity, loaded_allocated=torch.cuda.memory_allocated(),'
        assert source.count(anchor) == 1
        source = source.replace(anchor,
            "        native_plan_enabled=native_plan.enabled,\\n"
            "        environment={k:v for k,v in os.environ.items() if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'PYTHON', 'TORCH_', 'OMP_', 'KMP_'))},\\n" + anchor)
        compile(source, str(validator), 'exec')
        validator.write_text(source, encoding='utf-8')
    (stage/'doc').mkdir()"""),
    ("        runs.append(dict(name=name, args=cmd", """        effective = out/name/'environment.json'
        if name.startswith('nemotron-') and effective.exists():
            tune = Path(json.loads(effective.read_text())['environment']['EXLLAMAV3_TUNE_CACHE'])
        runs.append(dict(name=name, args=cmd"""),
])

generate('util/validate_v172_runtime.py', 'util/validate_v172_runtime.py', [
    ("    parser.add_argument('--glm-single-reason',", """    parser.add_argument('--openmp-blocktime-ms', type=int,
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
    parser.add_argument('--glm-single-reason',"""),
    ("    requested = list(a.only)", """    if a.openmp_blocktime_ms is not None:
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
    requested = list(a.only)"""),
    ("            '    import os, torch\\n'", """            '    import os, torch\\n'
            '    from exllamav3.util.openmp import openmp_status\\n'"""),
    ("'        torch_threads=torch.get_num_threads(), environment=", "'        torch_threads=torch.get_num_threads(), openmp=openmp_status(), environment="),
    ("    before = payload()", """    before = payload()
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
            purpose='matched policy control'), indent=2))"""),
    ("    if not a.test_cache_from and not a.isolated_tuning and set(a.only) <= correctness_models:",
     "    if not a.test_cache_from and not a.performance_cache_from and not a.isolated_tuning and set(a.only) <= correctness_models:"),
    ("        tune = out/(name+'-tune.bin')\n        if a.isolated_tuning:", """        if a.openmp_blocktime_ms is not None:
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
        if a.isolated_tuning or a.performance_cache_from:"""),
])

generate('util/run_v170_campaign.py', 'util/run_v172_campaign.py', [
    ("    env = dict(os.environ, CUDA_VISIBLE_DEVICES='2,1,0', EXL3_NGRAM_STREAM='1',", "    env = {k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}\n    env.update(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_NGRAM_STREAM='1', EXL3_WDDM_MEMORY='1', EXL3_NATIVE_PLAN='1', EXL3_TP_REDUCE_THREADS='1',"),
    ("environment=job.get('env', {}),", "environment={k:v for k,v in job_env.items() if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'OMP_', 'KMP_', 'PYTHON', 'TORCH_'))},"),
])
generate('util/run_v170_campaign.bat', 'util/run_v172_campaign.bat', [('run_v170_campaign.py', 'run_v172_campaign.py')])
generate('util/test_v170_integration.bat', 'util/test_v172_integration.bat', [('validate_v170_runtime.py', 'validate_v172_runtime.py')])
generate('util/package_v170.py', 'util/package_v172.py', [
    ('v1.7.0-integration/package/build-proof.json', 'v1.7.2-integration/package/build-proof.json'),
    ('native-results/hy4-tp/release-hy4-2-v2/proof.json', 'native-results/v1.7.0-integration/wheel-candidate-r2/proof.json'),
    ("version.startswith('1.7.0+')", "version.startswith('1.7.2+')"),
])
generate('util/validate_hy4_http.py', 'util/validate_v172_http.py', [
    ("VERSION='1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.1'",
     "VERSION='1.7.2+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2'"),
    ("env=dict(os.environ,CUDA_VISIBLE_DEVICES='2,1,0',EXL3_NGRAM_STREAM='1',EXL3_NATIVE_PLAN='1',",
     "env={k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}\n    env.update(CUDA_VISIBLE_DEVICES='2,1,0',EXL3_NGRAM_STREAM='1',EXL3_NATIVE_PLAN='1',EXL3_WDDM_MEMORY='1',EXL3_TP_REDUCE_THREADS='1',"),
    ("PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1')",
     "PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',\n             EXLLAMAV3_TUNE_CACHE=str(out/'tuning.bin'),TRITON_CACHE_DIR=str(out/'triton'))"),
    ("report=dict(command=command,config_hashes_before=before)",
     "report=dict(command=command,config_hashes_before=before,environment={k:v for k,v in env.items() if k.startswith(('EXL3_','EXLLAMAV3_','CUDA_','TRITON_','OMP_','KMP_','PYTHON','TORCH_'))})"),
])

generate('util/validate_v166_http.py', 'util/validate_v172_nemotron_http.py', [
    ("default='1.6.6+nativeplan.v2.tp.moe1'", "default='1.7.2+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2'"),
    ("('serve_nemotron_wheel_test.py', 'test_nemotron_tabby.py')",
     "('serve_nemotron_wheel_test.py', 'test_nemotron_tabby.py', 'v166_test_progress.py')"),
    ("    evidence = stage/'native-results/nemotron-wheel-test'",
     "    server = stage/'util/serve_nemotron_wheel_test.py'\n"
     "    source = server.read_text(encoding='utf-8')\n"
     "    source = source.replace(\"assert os.environ['CUDA_VISIBLE_DEVICES']=='2' and torch.cuda.device_count()==1\",\n"
     "        \"assert os.environ['CUDA_VISIBLE_DEVICES']=='2,1,0' and torch.cuda.device_count()==3\")\n"
     "    source = source.replace('import torch\\n', 'sys.path.insert(0, str(ROOT / '+chr(34)+'util'+chr(34)+'))\\nfrom v166_test_progress import pytest_configure\\npytest_configure(None)\\nimport torch\\n', 1)\n"
     "    server.write_text(source, encoding='utf-8')\n"
     "    evidence = stage/'native-results/nemotron-wheel-test'"),
    ("env = dict(os.environ, CUDA_VISIBLE_DEVICES='2', EXL3_NATIVE_MOE_ASSIGN='1',",
     "env = {k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}\n"
     "    env.update(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_NATIVE_MOE_ASSIGN='1', EXL3_NATIVE_PLAN='1',\n"
     "        EXL3_WDDM_MEMORY='1', EXL3_TP_REDUCE_THREADS='1', EXL3_NGRAM_STREAM='1',"),
    ("report = dict(pid=process.pid, command=command, config_hashes_before=before)",
     "report = dict(pid=process.pid, command=command, config_hashes_before=before,\n"
     "                environment={k:v for k,v in env.items() if k.startswith(('EXL3_','EXLLAMAV3_','CUDA_','TRITON_','PYTHON','TORCH_','OMP_','KMP_'))})"),
    ("                report['status_before'] = status",
     "                assert status['generator']['drafts'] == 3 and status['ir']\n                report['status_before'] = status"),
    ("same_input_oracles=len(shadow), observed_native_rows=sorted(dispatched), passed=True)",
     "same_input_oracles=len(shadow), observed_native_rows=sorted(dispatched),\n"
     "                    acceptance=[dict(name=r['name'], jobs=r['diagnostics']['jobs']) for r in rows], passed=True)"),
])

generate('util/validate_v172_nemotron_http.py', 'util/validate_v172_nemotron_http.py', [
    ("    server.write_text(source, encoding='utf-8')", """    source = source.replace('from exllamav3.modules import native_moe',
        'from exllamav3.modules import native_moe, native_plan\\n'
        'assert native_plan.enabled and os.environ["EXL3_NATIVE_PLAN"] == "1"\\n'
        'EXTENSION_SHA256 = hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest()', 1)
    source = source.replace("        ir=native_moe.enabled,mode=state['mode']",
        "        native_plan_enabled=native_plan.enabled,extension_sha256=EXTENSION_SHA256,\\n"
        "        environment={k:v for k,v in os.environ.items() if k.startswith(('EXL3_','EXLLAMAV3_','CUDA_','TRITON_','PYTHON','TORCH_','OMP_','KMP_'))},\\n"
        "        ir=native_moe.enabled,mode=state['mode']", 1)
    compile(source, str(server), 'exec')
    server.write_text(source, encoding='utf-8')"""),
    ("                report['status_before'] = status", """                assert status['native_plan_enabled']
                for name in ('CUDA_VISIBLE_DEVICES', 'EXL3_NATIVE_PLAN', 'EXL3_WDDM_MEMORY',
                             'EXL3_NGRAM_STREAM', 'EXL3_TP_REDUCE_THREADS'):
                    assert status['environment'][name] == env[name]
                report['status_before'] = status"""),
])
