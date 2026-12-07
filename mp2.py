"""Deep Learning Project 2: LoRA + GRPO for arithmetic reasoning with Qwen2.5-0.5B-Instruct.

Pipeline (each stage is a subcommand and runs in its own process):
  sample   rejection sampling: the *base model* answers every training question K times and keeps only
           correct, well-formatted completions (its own reasoning traces), plus a pass rate per question.
  sft      SFT warm start on those self-generated correct traces (training questions/answers only).
  grpo     GRPO with TRL on the questions the base model finds hard, starting from the SFT adapter.
  predict  one greedy completion per question, <=128 new tokens, fixed prompt, official parser, fp32.
  split    stratified holdout of train.csv (50 per template) for model selection; never trained on.

The official parser and reward (reward.py from the starter kit) are used unchanged.
No arithmetic is computed by Python at inference time: answers come only from the model's text.
"""
import argparse, csv, json, math, os, random, re, time
from collections import defaultdict
from pathlib import Path
from reward import parse_answer, arithmetic_reward, INVALID, messages as starter_messages

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
ATTN = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
MLP = ['gate_proj', 'up_proj', 'down_proj']

# ---------------------------------------------------------------- prompt (fixed; the same at train and test time)
# Two-shot chat demonstration. The worked examples are the PDF's illustrative examples, which appear in none of
# train/validation/test. On the frozen base model this prompt alone lifts validation accuracy from ~43%
# (starter prompt) to ~92% (measured on all 300 validation questions) because the 0.5B model copies the short
# step-per-line format instead of rambling or answering with no working.
INSTR = ('Calculate {expr}. Use standard order of operations. Show brief working, one step per line. '
         'End with a separate line FINAL: followed by the integer answer.')
# Candidate prompts, compared on the frozen model before any training; one is then fixed for training and inference.
# All use the same two handout questions and differ only in how finely the working is split. The one genuinely
# hard template is a 2-digit x 2-digit product ('a * b - c'), so v2/v3 put one partial product per line.
PROMPTS = {
    'v1': [('(43 - 17) * 6', '43 - 17 = 26\n26 * 6 = 20 * 6 + 6 * 6 = 120 + 36 = 156\nFINAL: 156'),
           ('23 * 14 - 37', '23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = 322\n322 - 37 = 285\nFINAL: 285')],
    'v2': [('(43 - 17) * 6', '43 - 17 = 26\n26 * 6 = 156\nFINAL: 156'),
           ('23 * 14 - 37', '23 * 14 = 23 * 10 + 23 * 4\n23 * 10 = 230\n23 * 4 = 92\n230 + 92 = 322\n322 - 37 = 285\nFINAL: 285')],
    'v3': [('(43 - 17) * 6', '43 - 17 = 26\n26 * 6 = 20 * 6 + 6 * 6 = 120 + 36 = 156\nFINAL: 156'),
           ('23 * 14 - 37', '23 * 14 = 23 * 10 + 23 * 4\n23 * 10 = 230\n23 * 4 = 20 * 4 + 3 * 4 = 80 + 12 = 92\n'
                            '230 + 92 = 322\n322 - 37 = 285\nFINAL: 285')],
}
PROMPT_CHOICES = [*PROMPTS, 'starter']

def messages(expr, prompt='v1'):
    """prompt='starter' reproduces the starter kit's template exactly (for the baseline numbers)."""
    if prompt == 'starter':
        return starter_messages(expr)
    m = []
    for q, ans in PROMPTS[prompt]:
        m += [{'role': 'user', 'content': INSTR.format(expr=q)}, {'role': 'assistant', 'content': ans}]
    return m + [{'role': 'user', 'content': INSTR.format(expr=expr)}]

def template(expr):
    """Question shape, e.g. 'n * n - n'. Used to stratify the holdout split and report accuracy per template."""
    return re.sub(r'\d+', 'n', expr)

def shows_working(text, expr):
    """Format check for SFT traces: at least one '=' step line per operator before the FINAL line.
    Rejects lucky bare guesses ('FINAL: 2030') so SFT does not teach the model to skip its working.
    Counts lines only; it does not evaluate any arithmetic."""
    n_ops = len(re.findall(r' [-+*] ', expr))
    return sum('=' in line for line in text.splitlines()[:-1]) >= n_ops

def resolve_prompt(a):
    """--prompt if given; otherwise the prompt saved with the adapter (inference.json); otherwise v1."""
    if a.prompt:
        return a.prompt
    adapter = getattr(a, 'adapter', None) or getattr(a, 'init_adapter', None)
    cfg = Path(adapter) / 'inference.json' if adapter else None
    return json.loads(cfg.read_text())['prompt'] if cfg and cfg.exists() else 'v1'

def save_inference_config(adapter_dir, prompt):
    (Path(adapter_dir) / 'inference.json').write_text(json.dumps(
        {'prompt': prompt, 'max_new_tokens': 128, 'decoding': 'greedy, one completion', 'precision': 'fp32'}, indent=2))

def chat(tok, expr, prompt):
    return tok.apply_chat_template(messages(expr, prompt), tokenize=False, add_generation_prompt=True)

# ---------------------------------------------------------------- helpers
def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def device():
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if os.environ.get('MP2_CPU_TEST'):  # tiny local smoke tests only
        return 'cpu'
    raise RuntimeError('Select a GPU runtime.')

def load_base(fp32=False):
    """fp32=True for submission inference: greedy decoding in 16-bit can flip near-ties depending on batch size
    and GPU, which would make the predictions harder for course staff to reproduce. The 0.5B model fits easily."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = device()
    bf16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8 and not fp32
    dtype = torch.bfloat16 if bf16 else (torch.float16 if dev == 'cuda' and not fp32 else torch.float32)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(dev)
    return model, tok, bf16

def lora_config(a):
    """LoRA on all 7 linear maps of every layer. MLP rank 2 + attention rank 1 = 964,608 params (<1M).
    "LoRA Without Regret" (Thinking Machines, 2025) finds that for RL, low rank on *all* layers (MLP included)
    beats higher rank on attention only."""
    from peft import LoraConfig
    return LoraConfig(task_type='CAUSAL_LM', r=a.mlp_rank, lora_alpha=a.alpha, target_modules=ATTN + MLP,
                      rank_pattern={m: a.attn_rank for m in ATTN}, lora_dropout=0.0, bias='none')

def prepare_trainable(model):
    """FP32 adapters (needed for FP16 grad scaling, harmless on BF16); count and enforce the 1M cap."""
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,} (cap {CAP:,})')
    assert 0 < n <= CAP, 'Parameter cap exceeded'
    return n

def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    ids = set(e if isinstance(e, list) else [e])
    ids.add(tok.convert_tokens_to_ids('<|im_end|>'))
    return ids

def gen_kwargs(tok, max_new, sample, temperature=1.0):
    # repetition_penalty=1.0 explicitly: Qwen's default generation_config uses 1.05, which penalises
    # repeating digits (bad for arithmetic) and would differ from how TRL samples during GRPO.
    kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, use_cache=True, repetition_penalty=1.0)
    if sample:
        kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    return kw

# ---------------------------------------------------------------- stage 1: rejection sampling
def sample(a):
    import torch
    from transformers import set_seed
    set_seed(a.seed)
    model, tok, _ = load_base()
    eos = eos_ids(model, tok)
    if a.adapter:   # re-measure pass rates with the SFT model, so GRPO trains where *it* is still uncertain
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    prompt = resolve_prompt(a)
    rows = read_csv(a.data)[: a.limit or None]
    kept, rates, t0 = [], [], time.monotonic()
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        inputs = tok([chat(tok, r['expression'], prompt) for r in batch], padding=True,
                     add_special_tokens=False, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, num_return_sequences=a.k, **gen_kwargs(tok, a.max_new_tokens, True, a.temperature))
        gen = ids[:, inputs['input_ids'].shape[1]:].tolist()
        for j, r in enumerate(batch):
            good = []
            for seq in gen[j * a.k:(j + 1) * a.k]:
                stop = next((t for t, x in enumerate(seq) if x in eos), None)
                if stop is None:  # truncated: invalid at inference time too
                    continue
                text = tok.decode(seq[:stop], skip_special_tokens=True).strip()
                if parse_answer(text) == int(r['answer']):
                    good.append((stop, text))
            rates.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                          'answer': r['answer'], 'pass_rate': len(good) / a.k})
            seen = set()
            for _, text in sorted(good):  # shortest correct traces that show their working, de-duplicated
                if shows_working(text, r['expression']) and text not in seen and len(seen) < a.keep:
                    seen.add(text)
                    kept.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'], 'completion': text})
        print(f'{min(i + a.batch, len(rows))}/{len(rows)} questions, {len(kept)} traces kept, {time.monotonic() - t0:.0f}s', flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    print(f'prompt {prompt} | adapter {a.adapter or "none (base model)"}')
    (a.output / 'sft.jsonl').write_text(''.join(json.dumps(k) + '\n' for k in kept))
    with (a.output / 'pass_rates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rates[0])); w.writeheader(); w.writerows(rates)
    for d in ('all', 'easy', 'medium', 'hard'):
        sub = [x['pass_rate'] for x in rates if d == 'all' or x['difficulty'] == d]
        solved = sum(p > 0 for p in sub)
        print(f'{d}: mean pass@1 {sum(sub) / len(sub):.2%} | solved at least once {solved}/{len(sub)}')

# ---------------------------------------------------------------- stage 2: SFT warm start
def sft(a):
    import torch
    from peft import get_peft_model
    from transformers import set_seed, get_cosine_schedule_with_warmup
    set_seed(a.seed); random.seed(a.seed)
    model, tok, bf16 = load_base()
    model = get_peft_model(model, lora_config(a))
    n = prepare_trainable(model)
    end = tok.convert_tokens_to_ids('<|im_end|>')
    prompt = resolve_prompt(a)
    examples = []
    for line in a.data.read_text().splitlines():
        d = json.loads(line)
        p = tok(chat(tok, d['expression'], prompt), add_special_tokens=False)['input_ids']
        c = tok(d['completion'], add_special_tokens=False)['input_ids'] + [end]
        examples.append((p, c))
    print(f'{len(examples)} SFT examples, prompt {prompt}')
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(examples) / a.bsz) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
    on_cuda = model.device.type == 'cuda'
    amp = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=on_cuda and not bf16)
    history, step, t0 = [], 0, time.monotonic()
    if on_cuda: torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(a.epochs):
        random.shuffle(examples)
        for i in range(0, len(examples), a.bsz):
            batch = examples[i:i + a.bsz]
            n_tok = sum(len(c) for _, c in batch)   # loss = mean over all completion tokens of the full batch
            loss_val = 0.0
            # Gradient accumulation over micro-batches: identical update, far less memory. Logits over the
            # 152k vocabulary are only kept (in fp32) for completion positions, never for the long prompt.
            for j in range(0, len(batch), a.micro_bsz):
                mb = batch[j:j + a.micro_bsz]
                L = max(len(p) + len(c) for p, c in mb)
                ids = torch.full((len(mb), L), tok.pad_token_id); labels = torch.full((len(mb), L), -100)
                mask = torch.zeros((len(mb), L), dtype=torch.long)
                for b, (p, c) in enumerate(mb):  # right padding; loss on completion tokens only
                    s = p + c
                    ids[b, :len(s)] = torch.tensor(s); mask[b, :len(s)] = 1
                    labels[b, len(p):len(s)] = torch.tensor(c)
                ids, labels, mask = ids.to(model.device), labels.to(model.device), mask.to(model.device)
                with torch.autocast(model.device.type, dtype=amp, enabled=on_cuda):
                    hidden = model.base_model.model.model(input_ids=ids, attention_mask=mask).last_hidden_state
                tgt = labels[:, 1:]; keep = tgt != -100
                with torch.autocast(model.device.type, dtype=amp, enabled=on_cuda):
                    logits = model.base_model.model.lm_head(hidden[:, :-1][keep])
                loss = torch.nn.functional.cross_entropy(logits.float(), tgt[keep], reduction='sum') / n_tok
                scaler.scale(loss).backward()
                loss_val += loss.item()
                del hidden, logits, loss
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            history.append({'step': step, 'epoch': epoch, 'loss': loss_val, 'lr': sched.get_last_lr()[0]})
            if step % 10 == 0 or step == total:
                mem = f' | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB' if on_cuda else ''
                print(f'step {step}/{total} loss {loss_val:.4f}{mem}', flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a.output / 'adapter')); tok.save_pretrained(str(a.output / 'adapter'))
    save_inference_config(a.output / 'adapter', prompt)
    (a.output / 'history.json').write_text(json.dumps(history, indent=2))
    stats = {'stage': 'sft', 'trainable_parameters': n, 'examples': len(examples), 'steps': step,
             'seconds': time.monotonic() - t0, 'seed': a.seed, 'lr': a.lr, 'epochs': a.epochs,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if on_cuda else None,
             'gpu': torch.cuda.get_device_name() if on_cuda else 'cpu'}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

# ---------------------------------------------------------------- stage 3: GRPO
def select_grpo_rows(a):
    """Keep questions with a useful learning signal. If every completion in a group gets the same reward,
    the advantage is zero and the question contributes nothing, so we drop most questions the base model
    already solves almost every time and keep everything it finds hard."""
    rows = read_csv(a.data)
    if not a.pass_rates:
        return rows
    rate = {r['id']: float(r['pass_rate']) for r in read_csv(a.pass_rates)}
    rng = random.Random(a.seed)
    out = [r for r in rows if rate.get(r['id'], 0.0) <= a.max_pass or rng.random() < a.keep_easy]
    for d in ('easy', 'medium', 'hard'):
        print(f'GRPO pool {d}: {sum(r["difficulty"] == d for r in out)}/{sum(r["difficulty"] == d for r in rows)}')
    return out

def auto_micro_bsz():
    """Completions per forward/backward pass, sized to GPU memory (no gradient checkpointing)."""
    import torch
    if not torch.cuda.is_available():
        return 4
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    return 32 if gib >= 70 else 16 if gib >= 35 else 8 if gib >= 20 else 4

def grpo(a):
    import torch
    from datasets import Dataset
    from peft import PeftModel, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    if a.vllm:   # colocated vLLM uses torch.distributed even on one GPU; a random port lets variants share a machine
        for k, v in {'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '1', 'MASTER_ADDR': 'localhost',
                     'MASTER_PORT': str(random.Random().randint(20000, 40000))}.items():
            os.environ.setdefault(k, v)
    model, tok, bf16 = load_base()
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
        print(f'Initialised from {a.init_adapter}')
    else:
        model = get_peft_model(model, lora_config(a))
    n = prepare_trainable(model)
    rows = select_grpo_rows(a)
    prompt = resolve_prompt(a)
    print(f'prompt {prompt}', flush=True)
    ds = Dataset.from_list([{'prompt': messages(r['expression'], prompt), 'answer': int(r['answer'])} for r in rows])
    on_cuda = model.device.type == 'cuda'
    per_step = a.prompts_per_step * a.G          # completions per optimizer step (default 8 x 16 = 128)
    micro = a.micro_bsz or auto_micro_bsz()
    while per_step % micro or micro % a.G and a.G % micro:
        micro //= 2
    accum = per_step // micro
    print(f'GRPO: {a.prompts_per_step} prompts x G={a.G} = {per_step} completions/step, '
          f'micro-batch {micro} x {accum} accumulation steps', flush=True)
    cfg = GRPOConfig(
        output_dir=str(a.output), max_steps=a.steps, seed=a.seed,
        # one optimizer step = prompts_per_step prompts x G completions, all generated in one batch
        per_device_train_batch_size=micro, gradient_accumulation_steps=accum,
        num_generations=a.G, max_prompt_length=512, max_completion_length=a.max_new_tokens,
        temperature=a.temperature, top_p=1.0, top_k=None, repetition_penalty=1.0,
        learning_rate=a.lr, lr_scheduler_type='cosine', warmup_ratio=0.05, max_grad_norm=1.0,
        beta=a.beta,                    # 0 => no reference model (DAPO / Dr.GRPO); LoRA rank already limits drift
        loss_type=a.loss_type,          # token-level aggregation, avoids the length bias of 'grpo'
        epsilon=0.2, epsilon_high=a.eps_high,  # DAPO "clip-higher" keeps exploration alive
        scale_rewards=not a.no_scale_rewards,  # off = Dr. GRPO: no per-group std normalisation
        mask_truncated_completions=False,  # truncation = wrong at inference, so penalise it
        num_iterations=1,
        bf16=bf16, fp16=on_cuda and not bf16,
        gradient_checkpointing=a.grad_ckpt,   # off on A100: otherwise generation runs without KV cache (slow)
        # vLLM only replaces how completions are sampled (same sampling settings); the loss, the log-probabilities
        # and the update are computed by the training model exactly as without it.
        use_vllm=a.vllm, **({'vllm_mode': 'colocate', 'vllm_gpu_memory_utilization': a.vllm_mem} if a.vllm else {}),
        logging_steps=5, save_strategy='steps', save_steps=a.save_steps,
        report_to='none', remove_unused_columns=False, use_cpu=not on_cuda)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=arithmetic_reward, train_dataset=ds)
    if on_cuda: torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    resume = a.resume and any(a.output.glob('checkpoint-*'))   # continue after a Colab disconnect
    if resume:
        print('Resuming from the latest checkpoint in', a.output)
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(a.output / 'adapter')); tok.save_pretrained(str(a.output / 'adapter'))
    save_inference_config(a.output / 'adapter', prompt)
    (a.output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {'stage': 'grpo', 'trainable_parameters': n, 'seconds': time.monotonic() - t0, 'steps': a.steps,
             'prompts': len(rows), 'G': a.G, 'prompts_per_step': a.prompts_per_step, 'micro_bsz': micro, 'grad_accum': accum,
             'lr': a.lr, 'beta': a.beta, 'temperature': a.temperature, 'seed': a.seed, 'prompt': prompt,
             'scale_rewards': not a.no_scale_rewards, 'vllm': a.vllm,
             'init_adapter': str(a.init_adapter) if a.init_adapter else None,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if on_cuda else None,
             'gpu': torch.cuda.get_device_name() if on_cuda else 'cpu'}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

# ---------------------------------------------------------------- stage 4: inference (the submission script)
def predict(a):
    import torch
    from peft import PeftModel
    model, tok, _ = load_base(fp32=a.precision == 'fp32')
    eos = eos_ids(model, tok)
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval(); model.config.use_cache = True
    prompt = resolve_prompt(a)
    print(f'prompt {prompt} | precision {a.precision} | adapter {a.adapter or "none"}', flush=True)
    rows = read_csv(a.data)[: a.limit or None]
    preds, traces, truncated, t0 = [], [], 0, time.monotonic()
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        inputs = tok([chat(tok, r['expression'], prompt) for r in batch], padding=True,
                     add_special_tokens=False, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, **gen_kwargs(tok, a.max_new_tokens, False))  # one greedy completion
        truncated += sum(not any(t in eos for t in seq) for seq in ids[:, inputs['input_ids'].shape[1]:].tolist())
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            p = parse_answer(t)
            preds.append({'id': r['id'], 'answer': p})
            traces.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                           'completion': t, 'prediction': p, 'answer': r.get('answer')})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    print(f'{len(preds)} predictions in {time.monotonic() - t0:.0f}s -> {a.output}')
    print(f'invalid format: {sum(p["answer"] == INVALID for p in preds)}/{len(preds)} | '
          f'hit the {a.max_new_tokens}-token limit: {truncated}/{len(preds)}')
    if rows and 'answer' in rows[0]:
        metrics = {}
        for level in ('all', 'easy', 'medium', 'hard'):
            pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
            if pairs:
                metrics[level] = sum(int(r['answer']) == p['answer'] for r, p in pairs) / len(pairs)
                print(f'{level}: {metrics[level]:.2%} (n={len(pairs)})')
        a.output.with_suffix('.metrics.json').write_text(json.dumps(metrics, indent=2))
        by = defaultdict(list)   # per question template: shows where the remaining errors are
        for r, p in zip(rows, preds):
            by[template(r['expression'])].append(int(r['answer']) == p['answer'])
        per = {k: {'correct': sum(v), 'n': len(v)} for k, v in sorted(by.items())}
        print('per template: ' + ' | '.join(f"{k}: {v['correct']}/{v['n']}" for k, v in per.items()))
        a.output.with_suffix('.templates.json').write_text(json.dumps(per, indent=2))

# ---------------------------------------------------------------- holdout split
def split(a):
    """Hold out a stratified slice of train.csv (never trained on) as a second model-selection set. At ~99%,
    one validation question is 0.33 points, too coarse to choose prompts or checkpoints on 300 questions alone."""
    rows = read_csv(a.data)
    rng = random.Random(a.seed)
    by = defaultdict(list)
    for r in rows:
        by[template(r['expression'])].append(r)
    hold = {r['id'] for k in sorted(by) for r in rng.sample(by[k], a.per_template)}
    for name, keep in (('train_fit.csv', False), ('holdout.csv', True)):
        with open(name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
            w.writerows(r for r in rows if (r['id'] in hold) == keep)
    print(f'holdout.csv: {len(hold)} questions ({a.per_template} per template) | train_fit.csv: {len(rows) - len(hold)}')

# ---------------------------------------------------------------- CLI
if __name__ == '__main__':
    P = argparse.ArgumentParser(); sub = P.add_subparsers(dest='mode', required=True)
    def common(s, seed=True):
        s.add_argument('--prompt', choices=PROMPT_CHOICES, default=None,
                       help='default: the prompt saved with --adapter (inference.json), else v1')
        s.add_argument('--max_new_tokens', type=int, default=128)
        if seed: s.add_argument('--seed', type=int, default=42)
    def lora(s):
        s.add_argument('--mlp_rank', type=int, default=2); s.add_argument('--attn_rank', type=int, default=1)
        s.add_argument('--alpha', type=int, default=32)

    s = sub.add_parser('sample'); common(s)
    s.add_argument('--data', type=Path, default=Path('train.csv')); s.add_argument('--output', type=Path, default=Path('rs'))
    s.add_argument('--k', type=int, default=16); s.add_argument('--keep', type=int, default=2)
    s.add_argument('--temperature', type=float, default=0.8); s.add_argument('--batch', type=int, default=48)
    s.add_argument('--limit', type=int, default=0)
    s.add_argument('--adapter', type=Path, help='sample with this adapter (e.g. the SFT model) instead of the base model')

    s = sub.add_parser('sft'); common(s); lora(s)
    s.add_argument('--data', type=Path, default=Path('rs/sft.jsonl')); s.add_argument('--output', type=Path, default=Path('sft'))
    s.add_argument('--lr', type=float, default=1e-4); s.add_argument('--epochs', type=int, default=2)
    s.add_argument('--bsz', type=int, default=32); s.add_argument('--micro_bsz', type=int, default=8)

    s = sub.add_parser('grpo'); common(s); lora(s)
    s.add_argument('--data', type=Path, default=Path('train.csv')); s.add_argument('--output', type=Path, default=Path('grpo'))
    s.add_argument('--init_adapter', type=Path); s.add_argument('--pass_rates', type=Path)
    s.add_argument('--max_pass', type=float, default=0.75); s.add_argument('--keep_easy', type=float, default=0.15)
    s.add_argument('--steps', type=int, default=300); s.add_argument('--lr', type=float, default=2e-5)
    s.add_argument('--G', type=int, default=16); s.add_argument('--prompts_per_step', type=int, default=8)
    s.add_argument('--micro_bsz', type=int, default=0, help='0 = choose from GPU memory'); s.add_argument('--resume', action='store_true')
    s.add_argument('--temperature', type=float, default=1.0)
    s.add_argument('--beta', type=float, default=0.0); s.add_argument('--loss_type', default='bnpo')
    s.add_argument('--eps_high', type=float, default=0.28); s.add_argument('--save_steps', type=int, default=50)
    s.add_argument('--grad_ckpt', action='store_true')
    s.add_argument('--no_scale_rewards', action='store_true', help='Dr. GRPO: do not divide advantages by the group std')
    s.add_argument('--vllm', action='store_true', help='sample GRPO completions with colocated vLLM (much faster)')
    s.add_argument('--vllm_mem', type=float, default=0.25, help='fraction of GPU memory reserved for vLLM')

    s = sub.add_parser('predict'); common(s, seed=False)
    s.add_argument('--data', type=Path, default=Path('validation.csv')); s.add_argument('--adapter', type=Path)
    s.add_argument('--output', type=Path, default=Path('predictions.csv')); s.add_argument('--batch', type=int, default=64)
    s.add_argument('--limit', type=int, default=0)
    s.add_argument('--precision', choices=['fp32', 'auto'], default='fp32', help='auto = bf16/fp16 (faster, less reproducible)')

    s = sub.add_parser('split')
    s.add_argument('--data', type=Path, default=Path('train.csv')); s.add_argument('--per_template', type=int, default=50)
    s.add_argument('--seed', type=int, default=42)

    a = P.parse_args()
    {'sample': sample, 'sft': sft, 'grpo': grpo, 'predict': predict, 'split': split}[a.mode](a)
