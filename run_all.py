"""Headless pipeline for any Linux GPU machine (no Colab, no Drive), trimmed to what the submission and report need.

    python run_all.py                                  # full run in runs/full
    python run_all.py --variants main,drgrpo           # two GRPO strategies at once (shared GPU or one per GPU)
    python run_all.py --quick                          # tiny run of every stage, for testing the runner

Order: GRPO config smoke test (2 steps, fails fast) | starter-kit baselines in the background | prompt comparison
on validation | rejection sampling | SFT | pass rates of the SFT model | GRPO variant(s) in parallel | late
checkpoints scored on validation | final adapter + submission.

Every stage is skipped when its output exists, so rerunning the same command resumes (GRPO from its last
checkpoint). Logs: <workdir>/logs/. Results: <workdir>/submission.csv, final_adapter/, results/summary.json.
"""
import argparse, csv, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parent
# GRPO strategies. 'sft' = start from the SFT adapter (if SFT did not hurt) with the SFT model's pass rates.
VARIANTS = {
    'main':      {'init': 'sft', 'extra': []},
    'drgrpo':    {'init': 'sft', 'extra': ['--no_scale_rewards']},   # Dr. GRPO: no per-group std normalisation
    'from_base': {'init': None,  'extra': []},                       # GRPO from a fresh LoRA, base pass rates
}
P = argparse.ArgumentParser()
P.add_argument('--quick', action='store_true', help='tiny run of every stage')
P.add_argument('--workdir', type=Path, help='default: runs/quick or runs/full')
P.add_argument('--variants', default='main', help=f'comma-separated GRPO strategies from {list(VARIANTS)}')
P.add_argument('--prompts', default='v1,v2,v3', help='candidate prompts compared on the frozen model')
P.add_argument('--prompt', help='skip the comparison and use this prompt')
P.add_argument('--skip_starter_grpo', action='store_true', help='skip the supplied baseline.py GRPO run')
P.add_argument('--seed', type=int, default=42)
P.add_argument('--sample_k', type=int, default=16); P.add_argument('--resample_k', type=int, default=8)
P.add_argument('--sample_t', type=float, default=0.8)
P.add_argument('--sft_lr', type=float, default=1e-4); P.add_argument('--sft_epochs', type=int, default=2)
P.add_argument('--grpo_steps', type=int, default=300); P.add_argument('--grpo_lr', type=float, default=2e-5)
P.add_argument('--grpo_G', type=int, default=16); P.add_argument('--grpo_T', type=float, default=1.0)
P.add_argument('--grpo_beta', type=float, default=0.0); P.add_argument('--save_steps', type=int, default=50)
P.add_argument('--vllm', action='store_true', help='GRPO samples with colocated vLLM (needs setup_env.sh --vllm)')
P.add_argument('--eval_from', type=float, default=0.66, help='score checkpoints from this fraction of training on')
a = P.parse_args()
if a.quick:
    a.sample_k, a.resample_k, a.sft_epochs, a.grpo_steps, a.save_steps = 4, 4, 1, 10, 5
variants = a.variants.split(',')
assert all(v in VARIANTS for v in variants), f'unknown variant in {variants}'

W = (a.workdir or REPO / 'runs' / ('quick' if a.quick else 'full')).resolve()
(W / 'logs').mkdir(parents=True, exist_ok=True); (W / 'results').mkdir(exist_ok=True)
os.chdir(W)
for f in ('train.csv', 'validation.csv', 'test.csv'):
    if not Path(f).exists():
        shutil.copy(REPO / f, f)
LIMIT = ['--limit', '60'] if a.quick else []
VLLM = ['--vllm'] if a.vllm else []
SAMPLE_LIMIT = ['--limit', '96'] if a.quick else []
T0 = time.monotonic()

def gpus():
    """(count, GiB per GPU) from nvidia-smi; (1, 80) when it is unavailable (e.g. testing the runner on a laptop)."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, check=True).stdout.split()
        return len(out), min(int(x) for x in out) / 1024
    except Exception:
        return 1, 80.0
N_GPU, GPU_GIB = gpus()

def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{(time.monotonic() - T0) / 60:.0f}m] {msg}'
    print(line, flush=True)
    with open('logs/run_all.log', 'a') as f:
        f.write(line + '\n')

def start(name, script, *args, gpu=None, echo=False):
    """Start a stage in a fresh process; its output goes to logs/<name>.log (and to the console if echo)."""
    cmd = [sys.executable, '-u', str(REPO / script), *map(str, args)]
    log(f'{name}{"" if gpu is None else f" [gpu {gpu}]"}: {" ".join(cmd[2:])}')
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TF_CPP_MIN_LOG_LEVEL='3',
               TOKENIZERS_PARALLELISM='false')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    lf = open(f'logs/{name}.log', 'a')
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE if echo else lf, stderr=subprocess.STDOUT, text=True, env=env)
    p.name, p.lf, p.echo = name, lf, echo
    return p

def wait(p):
    if p.echo:
        for line in p.stdout:
            print(line, end='', flush=True); p.lf.write(line)
    code = p.wait(); p.lf.close()
    if code != 0:
        log(f'FAILED: {p.name} (see {W}/logs/{p.name}.log)'); sys.exit(1)

def run(name, script, *args, gpu=None):
    wait(start(name, script, *args, gpu=gpu, echo=True))

def done(path):
    if Path(path).exists():
        log(f'[skip] {path} exists')
        return True
    return False

def metrics(path):
    return json.loads(Path(path).with_suffix('.metrics.json').read_text())

def starter_metrics(pred_path):
    """baseline.py prints but does not save metrics; compute them from its predictions."""
    out = Path(pred_path).with_suffix('.metrics.json')
    if out.exists() or not Path(pred_path).exists():
        return
    truth = {r['id']: r for r in csv.DictReader(open('validation.csv'))}
    pred = {r['id']: int(r['answer']) for r in csv.DictReader(open(pred_path))}
    m = {}
    for d in ('all', 'easy', 'medium', 'hard'):
        ids = [i for i in pred if d == 'all' or truth[i]['difficulty'] == d]
        if ids:
            m[d] = sum(pred[i] == int(truth[i]['answer']) for i in ids) / len(ids)
    out.write_text(json.dumps(m, indent=2))

def evaluate(tag, *extra):
    """Validation accuracy of one model (mp2.py predict: FP32, one greedy completion, <=128 tokens)."""
    path = f'results/{tag}_validation.csv'
    if not Path(path).with_suffix('.metrics.json').exists():
        run(f'predict_{tag}', 'mp2.py', 'predict', '--data', 'validation.csv', '--output', path, *extra, *LIMIT)
    return metrics(path)['all']

log(f'workdir {W} | quick={a.quick} | variants {variants} | {N_GPU} GPU(s) x {GPU_GIB:.0f} GiB')
run('reward_selftest', 'reward.py')

# 0. Fail fast: 2 GRPO steps exercise TRL, PEFT and the reward before any long stage runs.
if not done('logs/.grpo_smoke_ok'):
    run('grpo_smoke', 'mp2.py', 'grpo', '--data', 'train.csv', '--output', 'smoke_grpo', '--steps', 2, '--G', 4,
        '--prompts_per_step', 2, '--max_new_tokens', 32, '--save_steps', 1000, '--micro_bsz', 8, *VLLM)
    shutil.rmtree('smoke_grpo', ignore_errors=True); Path('logs/.grpo_smoke_ok').touch()

# Starter-kit baselines (frozen model + 150-step GRPO), independent of everything else: run in the background,
# on the last GPU, while our stages run.
def starter_chain():
    gpu = N_GPU - 1
    if not Path('results/base_starter_validation.csv').exists():
        wait(start('base_starter', 'baseline.py', 'predict', '--data', 'validation.csv',
                   '--output', 'results/base_starter_validation.csv', *LIMIT, gpu=gpu))
    if not a.skip_starter_grpo and not Path('results/starter_grpo_validation.csv').exists():
        wait(start('starter_grpo_train', 'baseline.py', 'train', '--steps', 5 if a.quick else 150,
                   '--output', 'starter_run', gpu=gpu))
        wait(start('starter_grpo_predict', 'baseline.py', 'predict', '--adapter', 'starter_run/adapter',
                   '--data', 'validation.csv', '--output', 'results/starter_grpo_validation.csv', *LIMIT, gpu=gpu))
    log('starter baselines done')
starter = threading.Thread(target=starter_chain, daemon=True); starter.start()

# 1. Prompt comparison on the frozen model (validation only)
prompts = [a.prompt] if a.prompt else a.prompts.split(',')
base = {p: evaluate(f'base_{p}', '--prompt', p) for p in prompts}
log('frozen model, validation: ' + ' | '.join(f'{p} {acc:.2%}' for p, acc in base.items()))
PROMPT = max(prompts, key=base.get)
log(f'prompt fixed for training and inference: {PROMPT}')

# 2. Rejection sampling with the base model, on all of train.csv
if not done('rs/pass_rates.csv'):
    run('sample_base', 'mp2.py', 'sample', '--data', 'train.csv', '--output', 'rs', '--prompt', PROMPT,
        '--k', a.sample_k, '--temperature', a.sample_t, '--seed', a.seed, *SAMPLE_LIMIT)

# 3. SFT warm start; used as the GRPO start only if it does not lower validation accuracy
if not done('sft/stats.json'):
    run('sft', 'mp2.py', 'sft', '--data', 'rs/sft.jsonl', '--output', 'sft', '--prompt', PROMPT,
        '--lr', a.sft_lr, '--epochs', a.sft_epochs, '--seed', a.seed)
sft_acc = evaluate('sft', '--adapter', 'sft/adapter')
SFT_OK = sft_acc >= base[PROMPT]
log(f'base {base[PROMPT]:.2%} | SFT {sft_acc:.2%} -> SFT used as GRPO start: {SFT_OK}')
if SFT_OK and any(VARIANTS[v]['init'] == 'sft' for v in variants) and not done('rs_sft/pass_rates.csv'):
    run('sample_sft', 'mp2.py', 'sample', '--data', 'train.csv', '--output', 'rs_sft', '--adapter', 'sft/adapter',
        '--prompt', PROMPT, '--k', a.resample_k, '--temperature', a.sample_t, '--seed', a.seed, *SAMPLE_LIMIT)

# 4. GRPO variants, all at once: one per GPU, or sharing a GPU (each process is mostly waiting on generation,
#    so two on one GPU finish well before two in a row would).
if a.vllm and starter.is_alive():   # vLLM cannot share the GPU (see below)
    log('waiting for the starter baselines before vLLM GRPO...'); starter.join()
procs = []
for i, v in enumerate(variants):
    out = Path(f'grpo_{v}')
    if done(out / 'stats.json'):
        continue
    init = 'sft/adapter' if VARIANTS[v]['init'] == 'sft' and SFT_OK else None
    gpu = i % N_GPU
    sharing = sum(j % N_GPU == gpu for j in range(len(variants))) + (starter.is_alive() and gpu == N_GPU - 1)
    if a.vllm:   # vLLM budgets memory as a share of the whole GPU, including other processes: run alone
        sharing = 1
    micro = ['--micro_bsz', 16] if sharing > 1 and GPU_GIB < 120 else []   # same update, less memory
    vllm = [*VLLM, '--vllm_mem', 0.3] if a.vllm else []
    procs.append(start(f'grpo_{v}', 'mp2.py', 'grpo', '--data', 'train.csv', '--output', out, '--prompt', PROMPT,
                       '--pass_rates', 'rs_sft/pass_rates.csv' if init else 'rs/pass_rates.csv',
                       '--steps', a.grpo_steps, '--lr', a.grpo_lr, '--G', a.grpo_G, '--temperature', a.grpo_T,
                       '--beta', a.grpo_beta, '--save_steps', a.save_steps, '--seed', a.seed, '--resume', *micro, *vllm,
                       *(['--init_adapter', init] if init else []), *VARIANTS[v]['extra'],
                       gpu=gpu if N_GPU > 1 or len(variants) > 1 else None, echo=len(variants) == 1))
    if a.vllm:
        wait(procs[-1])   # one at a time (each is a few minutes with vLLM)
if procs and not a.vllm:
    log(f'GRPO running: {[p.name for p in procs]} (progress: tail -f {W}/logs/grpo_*.log)')
for p in procs if not a.vllm else []:
    wait(p)

# 5. Score late checkpoints + final adapter of every variant on validation; pick the best
scores = {}
for v in variants:
    cks = [c for c in Path(f'grpo_{v}').glob('checkpoint-*')
           if a.eval_from * a.grpo_steps <= int(c.name.split('-')[1]) < a.grpo_steps]   # last one == adapter
    for c in sorted(cks, key=lambda c: int(c.name.split('-')[1])) + [Path(f'grpo_{v}/adapter')]:
        scores[str(c)] = evaluate(f'grpo_{v}_{c.name}', '--adapter', c, '--prompt', PROMPT)
        log(f'{str(c):28s} validation {scores[str(c)]:.2%}')
BEST = max(scores, key=lambda c: (scores[c], c.endswith('/adapter')))   # ties -> a final adapter
log(f'BEST: {BEST}')

# 6. Final adapter and submission with the exact inference command
FINAL = Path('final_adapter')
shutil.rmtree(FINAL, ignore_errors=True)
shutil.copytree(BEST, FINAL, ignore=shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state.pth',
                                                           'training_args.bin', 'trainer_state.json'))
(FINAL / 'inference.json').write_text(json.dumps(
    {'prompt': PROMPT, 'max_new_tokens': 128, 'decoding': 'greedy, one completion', 'precision': 'fp32'}, indent=2))
run('final_validation', 'mp2.py', 'predict', '--adapter', FINAL, '--data', 'validation.csv', '--output', 'results/final_validation.csv')
run('final_test', 'mp2.py', 'predict', '--adapter', FINAL, '--data', 'test.csv', '--output', 'submission.csv')
sub = list(csv.DictReader(open('submission.csv'))); test = list(csv.DictReader(open('test.csv')))
assert [r['id'] for r in sub] == [r['id'] for r in test] and len(sub) == 600, 'submission ids do not match test.csv'
log(f'submission.csv ready ({sum(int(r["answer"]) == -999999 for r in sub)} invalid answers)')

if starter.is_alive():
    log('waiting for the starter baselines to finish...')
starter.join()
for f in ('results/base_starter_validation.csv', 'results/starter_grpo_validation.csv'):
    starter_metrics(f)
rows = {'base_starter_prompt': 'results/base_starter_validation.csv', f'base_{PROMPT}': f'results/base_{PROMPT}_validation.csv',
        'starter_grpo_150': 'results/starter_grpo_validation.csv', 'sft_only': 'results/sft_validation.csv',
        'final': 'results/final_validation.csv'}
summary = {'prompt': PROMPT, 'sft_used': SFT_OK, 'variants': variants, 'best_checkpoint': BEST,
           'trainable_parameters': json.loads(Path(f'grpo_{variants[0]}/stats.json').read_text())['trainable_parameters'],
           'validation': {k: metrics(v) for k, v in rows.items() if Path(v).with_suffix('.metrics.json').exists()},
           'checkpoints_validation': scores, 'frozen_prompts_validation': base,
           'grpo_minutes': {v: round(json.loads(Path(f'grpo_{v}/stats.json').read_text()).get('seconds', 0) / 60, 1) for v in variants},
           'total_minutes': round((time.monotonic() - T0) / 60, 1), 'quick': a.quick}
Path('results/summary.json').write_text(json.dumps(summary, indent=2))
log('summary:\n' + json.dumps(summary, indent=2))
log(f'DONE -> {W}/submission.csv')
