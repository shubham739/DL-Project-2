"""Headless version of project2_grpo_submission1.ipynb for any Linux GPU machine (no Colab, no Drive).

    python run_all.py --quick          # ~10 min smoke test of every stage, in runs/quick
    python run_all.py                  # full run, in runs/full (resumable: rerun after any interruption)

Every stage runs mp2.py / baseline.py in a fresh process and is skipped when its output already exists, so a
crashed or interrupted run continues where it stopped (GRPO resumes from its last checkpoint). Each stage's
output is also written to <workdir>/logs/<stage>.log. The final files are <workdir>/submission.csv,
<workdir>/final_adapter/ and <workdir>/results/summary.json.
"""
import argparse, csv, json, os, shutil, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent
P = argparse.ArgumentParser()
P.add_argument('--quick', action='store_true', help='tiny smoke test of every stage')
P.add_argument('--workdir', type=Path, help='default: runs/quick or runs/full')
P.add_argument('--prompts', default='v1,v2,v3', help='candidate prompts compared on the frozen model')
P.add_argument('--prompt', help='skip the comparison and use this prompt')
P.add_argument('--skip_starter_grpo', action='store_true', help='skip the supplied baseline.py GRPO run')
P.add_argument('--no_scale_rewards', action='store_true', help='Dr. GRPO variation')
P.add_argument('--seed', type=int, default=42)
P.add_argument('--sample_k', type=int, default=16); P.add_argument('--sample_t', type=float, default=0.8)
P.add_argument('--sft_lr', type=float, default=1e-4); P.add_argument('--sft_epochs', type=int, default=2)
P.add_argument('--grpo_steps', type=int, default=300); P.add_argument('--grpo_lr', type=float, default=2e-5)
P.add_argument('--grpo_G', type=int, default=16); P.add_argument('--grpo_T', type=float, default=1.0)
P.add_argument('--grpo_beta', type=float, default=0.0); P.add_argument('--save_steps', type=int, default=50)
a = P.parse_args()
if a.quick:
    a.sample_k, a.sft_epochs, a.grpo_steps, a.save_steps = 4, 1, 10, 5

W = (a.workdir or REPO / 'runs' / ('quick' if a.quick else 'full')).resolve()
(W / 'logs').mkdir(parents=True, exist_ok=True); (W / 'results').mkdir(exist_ok=True)
os.chdir(W)
for f in ('train.csv', 'validation.csv', 'test.csv'):
    if not Path(f).exists():
        shutil.copy(REPO / f, f)
LIMIT = ['--limit', '60'] if a.quick else []
SAMPLE_LIMIT = ['--limit', '96'] if a.quick else []
T0 = time.monotonic()

def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{(time.monotonic() - T0) / 60:.0f}m] {msg}'
    print(line, flush=True)
    with open('logs/run_all.log', 'a') as f:
        f.write(line + '\n')

def run(name, script, *args):
    """One stage in a fresh process (frees GPU memory between stages); output streamed and logged."""
    cmd = [sys.executable, '-u', str(REPO / script), *map(str, args)]
    log(f'{name}: {" ".join(cmd[2:])}')
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TF_CPP_MIN_LOG_LEVEL='3',
               TOKENIZERS_PARALLELISM='false')
    with open(f'logs/{name}.log', 'a') as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            print(line, end='', flush=True); lf.write(line)
    if p.wait() != 0:
        log(f'FAILED: {name} (see {W}/logs/{name}.log)'); sys.exit(1)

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
    if out.exists():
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
    res = {}
    for split in ('validation', 'holdout'):
        path = f'results/{tag}_{split}.csv'
        if not Path(path).with_suffix('.metrics.json').exists():
            run(f'predict_{tag}_{split}', 'mp2.py', 'predict', '--data', f'{split}.csv', '--output', path, *extra, *LIMIT)
        res[split] = metrics(path)
    return res

def combined(m):
    return (m['validation']['all'] + m['holdout']['all']) / 2

log(f'workdir {W} | quick={a.quick}')
run('reward_selftest', 'reward.py')

# 1. holdout split and frozen-model baselines
if not done('holdout.csv'):
    run('split', 'mp2.py', 'split', '--data', 'train.csv', '--seed', a.seed)
if not done('results/base_starter_validation.csv'):
    run('base_starter', 'baseline.py', 'predict', '--data', 'validation.csv',
        '--output', 'results/base_starter_validation.csv', *LIMIT)
starter_metrics('results/base_starter_validation.csv')
prompts = [a.prompt] if a.prompt else a.prompts.split(',')
base = {p: evaluate(f'base_{p}', '--prompt', p) for p in prompts}
for p, m in base.items():
    log(f'base {p}: validation {m["validation"]["all"]:.2%} | holdout {m["holdout"]["all"]:.2%} | mean {combined(m):.2%}')
PROMPT = max(prompts, key=lambda p: combined(base[p]))
log(f'prompt fixed for training and inference: {PROMPT}')

# 2. rejection sampling with the base model
if not done('rs/pass_rates.csv'):
    run('sample_base', 'mp2.py', 'sample', '--data', 'train_fit.csv', '--output', 'rs', '--prompt', PROMPT,
        '--k', a.sample_k, '--temperature', a.sample_t, '--seed', a.seed, *SAMPLE_LIMIT)

# 3. SFT warm start, then pass rates of the SFT model
if not done('sft/stats.json'):
    run('sft', 'mp2.py', 'sft', '--data', 'rs/sft.jsonl', '--output', 'sft', '--prompt', PROMPT,
        '--lr', a.sft_lr, '--epochs', a.sft_epochs, '--seed', a.seed)
sft_m = evaluate('sft', '--adapter', 'sft/adapter')
INIT = 'sft/adapter' if combined(sft_m) >= combined(base[PROMPT]) else None
log(f'base {combined(base[PROMPT]):.2%} | SFT {combined(sft_m):.2%} -> GRPO init: {INIT or "fresh LoRA"}')
PASS_RATES = 'rs/pass_rates.csv'
if INIT:
    if not done('rs_sft/pass_rates.csv'):
        run('sample_sft', 'mp2.py', 'sample', '--data', 'train_fit.csv', '--output', 'rs_sft', '--adapter', INIT,
            '--prompt', PROMPT, '--k', a.sample_k, '--temperature', a.sample_t, '--seed', a.seed, *SAMPLE_LIMIT)
    PASS_RATES = 'rs_sft/pass_rates.csv'

# 4. GRPO
if not done('grpo/stats.json'):
    run('grpo', 'mp2.py', 'grpo', '--data', 'train_fit.csv', '--pass_rates', PASS_RATES, '--output', 'grpo',
        '--prompt', PROMPT, '--steps', a.grpo_steps, '--lr', a.grpo_lr, '--G', a.grpo_G,
        '--temperature', a.grpo_T, '--beta', a.grpo_beta, '--save_steps', a.save_steps, '--seed', a.seed,
        '--resume', *(['--init_adapter', INIT] if INIT else []), *(['--no_scale_rewards'] if a.no_scale_rewards else []))

# 5. checkpoint selection on validation + holdout
cands = sorted(Path('grpo').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1])) + [Path('grpo/adapter')]
scores = {str(c): evaluate(f'grpo_{c.name}', '--adapter', c, '--prompt', PROMPT) for c in cands}
for c, m in scores.items():
    log(f'{c:24s} validation {m["validation"]["all"]:.2%} | holdout {m["holdout"]["all"]:.2%} | mean {combined(m):.2%}')
BEST = max(scores, key=lambda c: (combined(scores[c]), c == 'grpo/adapter'))
log(f'BEST: {BEST}')

# 6. starter-kit GRPO baseline (required for the report)
if not a.skip_starter_grpo:
    if not done('results/starter_grpo_validation.csv'):
        run('starter_grpo_train', 'baseline.py', 'train', '--steps', 5 if a.quick else 150, '--output', 'starter_run')
        run('starter_grpo_predict', 'baseline.py', 'predict', '--adapter', 'starter_run/adapter', '--data', 'validation.csv',
            '--output', 'results/starter_grpo_validation.csv', *LIMIT)
    starter_metrics('results/starter_grpo_validation.csv')

# 7. final adapter and submission, with the exact inference command
FINAL = Path('final_adapter')
shutil.rmtree(FINAL, ignore_errors=True)
shutil.copytree(BEST, FINAL, ignore=shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state.pth',
                                                           'training_args.bin', 'trainer_state.json'))
(FINAL / 'inference.json').write_text(json.dumps(
    {'prompt': PROMPT, 'max_new_tokens': 128, 'decoding': 'greedy, one completion', 'precision': 'fp32'}, indent=2))
for data, out in (('validation.csv', 'results/final_validation.csv'), ('holdout.csv', 'results/final_holdout.csv'),
                  ('test.csv', 'submission.csv')):
    run(f'final_{Path(data).stem}', 'mp2.py', 'predict', '--adapter', FINAL, '--data', data, '--output', out)

sub = list(csv.DictReader(open('submission.csv'))); test = list(csv.DictReader(open('test.csv')))
assert [r['id'] for r in sub] == [r['id'] for r in test] and len(sub) == 600, 'submission ids do not match test.csv'
rows = {'base_starter_prompt': 'results/base_starter_validation.csv', f'base_{PROMPT}': f'results/base_{PROMPT}_validation.csv',
        'starter_grpo_150': 'results/starter_grpo_validation.csv', 'sft_only': 'results/sft_validation.csv',
        'final': 'results/final_validation.csv'}
summary = {'prompt': PROMPT, 'grpo_init': INIT, 'best_checkpoint': BEST, 'quick': a.quick,
           'invalid_in_submission': sum(int(r['answer']) == -999999 for r in sub),
           'trainable_parameters': json.loads(Path('grpo/stats.json').read_text())['trainable_parameters'],
           'validation': {k: metrics(v) for k, v in rows.items() if Path(v).with_suffix('.metrics.json').exists()},
           'final_holdout': metrics('results/final_holdout.csv'),
           'checkpoints': {c: {'validation': m['validation']['all'], 'holdout': m['holdout']['all']} for c, m in scores.items()},
           'minutes': round((time.monotonic() - T0) / 60, 1)}
Path('results/summary.json').write_text(json.dumps(summary, indent=2))
log('summary:\n' + json.dumps(summary, indent=2))
log(f'DONE -> {W}/submission.csv')
