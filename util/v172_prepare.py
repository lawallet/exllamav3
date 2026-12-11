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
    ("if a.version.startswith('1.7.0'):", "if a.version.startswith(('1.7.0', '1.7.2')):"),
    ("evidence = ROOT/'native-results/v1.7.0-integration'", "evidence = ROOT/'native-results/v1.7.2-integration'"),
    ("*sorted((evidence/'candidate-models').glob('*'))", "*sorted((evidence/'gates').glob('*'))"),
    ("env = dict(os.environ, CUDA_VISIBLE_DEVICES='2,1,0', EXL3_NGRAM_STREAM='1', EXL3_NATIVE_PLAN='0',",
     "env = {k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}\n    env.update(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_WDDM_MEMORY='1', EXL3_TP_REDUCE_THREADS='1', EXL3_NGRAM_STREAM='1', EXL3_NATIVE_PLAN='0',"),
    ("        tune = out/(name+'-tune.bin')", "        if cmd[0] == 'util/hy4_gate_entry.py':\n            job_env['EXL3_NATIVE_PLAN'] = '1'\n        (out/(name+'-environment.json')).write_text(json.dumps({k:v for k,v in job_env.items() if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'OMP_', 'KMP_', 'PYTHON', 'TORCH_'))}, indent=2))\n        tune = out/(name+'-tune.bin')"),
    ("    unknown = set(a.only) - jobs.keys()", "    jobs['v172-contracts'] = (['-m', 'pytest', 'tests/test_v172_compatibility.py', 'tests/cache/test_disk_cache.py::test_unreadable_checkpoint_falls_back_to_a_lower_one', 'tests/test_native_upstream_residual.py', 'tests/test_native_hy4_tp_contracts.py', 'tests/tp/test_tp_export_mla.py', 'tests/modules/moe/test_grouped_dispatch_once.py', 'tests/kernels/hyperconnections/test_attn_res.py', '-q', '-p', 'util.v166_test_progress', '--tb=short', '--junitxml='+str(out/'v172-contracts.xml')], '2,1,0')\n    unknown = set(a.only) - jobs.keys()"),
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
    ("env=dict(os.environ,CUDA_VISIBLE_DEVICES='2,1,0',EXL3_NGRAM_STREAM='1',EXL3_NATIVE_PLAN='1',",
     "env=dict(os.environ,CUDA_VISIBLE_DEVICES='2,1,0',EXL3_NGRAM_STREAM='1',EXL3_NATIVE_PLAN='1',EXL3_WDDM_MEMORY='1',EXL3_TP_REDUCE_THREADS='1',"),
    ("report=dict(command=command,config_hashes_before=before)",
     "report=dict(command=command,config_hashes_before=before,environment={k:v for k,v in env.items() if k.startswith(('EXL3_','EXLLAMAV3_','CUDA_','TRITON_','OMP_','KMP_','PYTHON','TORCH_'))})"),
])
