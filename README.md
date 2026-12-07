# DL Project 2: LoRA + GRPO arithmetic reasoning

Fine-tunes **Qwen/Qwen2.5-0.5B-Instruct** to solve integer arithmetic with a LoRA adapter of **964,608 trainable parameters** (cap: 1,000,000), trained with GRPO after a supervised warm start on the model's own correct answers.

Built for NYU Tandon Deep Learning, Fall 2026, Project 2. The rules: one greedy completion per question, at most 128 new tokens, a fixed prompt, and the official answer parser. Only `train.csv` may be used for training, and validation only for evaluation and selection. The model computes every answer itself; no calculator is used at inference.

## Results

**The submitted model answers 99.00% of the 300 validation questions correctly (97% of the hard ones) and scored 0.98889 on the Kaggle public leaderboard (178 of 180).**

| Model (validation, 300 questions) | Trainable params | Overall | Easy | Medium | Hard |
|---|---:|---:|---:|---:|---:|
| Frozen model, starter prompt | 0 | 46.33% | 95% | 41% | 3% |
| Starter GRPO baseline (`baseline.py`, 150 steps) | 540,672 | 48.00% | 96% | 45% | 3% |
| Frozen model, our prompt (v2) | 0 | 94.67% | 100% | 99% | 85% |
| SFT only | 964,608 | 95.33% | 100% | 100% | 86% |
| **SFT + GRPO (submitted)** | **964,608** | **99.00%** | **100%** | **100%** | **97%** |

| GRPO run | Change | Steps | GRPO time (one H100) | Validation | Kaggle public |
|---|---|---:|---:|---:|---:|
| **Run 1, `main`** (submitted) | Advantages normalised by group std | 300 | 32 min* | **99.00%** | **0.98889** |
| Run 1, `drgrpo` | No std normalisation (Dr. GRPO) | 300 | 32 min* | 99.00% | not submitted |
| Run 2 | `main` with vLLM sampling | 600 | 17 min | 99.00% | 0.97778 |

\*Both run 1 variants trained at the same time on one GPU. Run 1 took 44 minutes end to end, including baselines, sampling, SFT, checkpoint scoring and the submission.

### What the experiments showed

- **The prompt was the biggest single lever.** A two-shot prompt raised the frozen model from 46.33% to as much as 94.67%. Three formats were compared: one operation per line (v1, 92.00%), one partial product per line (v2, 94.67%), and v2 with 2-digit × 1-digit products also split (v3, 89.33%). A fourth that split each subtraction into tens and units scored 91.33% and was not kept. More finely split working did not help this 0.5B model.
- **SFT mostly made the model consistent.** It added 0.67 points on validation, but raised the training pass rate (16 samples per question at T=0.8) from 85.63% to 94.58%.
- **GRPO fixed most of the hard errors:** hard accuracy rose from 86% to 97%. The three remaining validation errors are single-step slips in otherwise correct working: `57 * 70 = 4090`, `7566 - 68 = 7508`, and `62 - 13 = 59`.
- **Std normalisation made no difference:** `main` and `drgrpo` both reached 99.00%.
- **Longer GRPO did not help.** By step 300, 97% of the 16-answer groups got the same reward for every answer, which gives no gradient. Run 2's 600 steps reached the same validation accuracy and scored lower on the public leaderboard.
- **The starter GRPO baseline barely moved** (46.33% to 48.00%). With the starter prompt the model answers in about 7 tokens without working, and its training reward stayed flat at about 0.48.
- **Differences of one or two questions are noise.** At 99%, the standard error on 300 validation questions is about 0.6 points, and one public-leaderboard question is 0.56 points.

Each configuration has one seed (42). Kaggle scores are public-leaderboard scores on 180 of the 600 test questions.

## Method

1. **Prompt selection.** Fixed two-shot chat prompts (`--prompt v1|v2|v3`) are compared on the frozen model on validation. The best (v2) is used for training and inference and is saved with each adapter in `inference.json`. Both worked examples are the handout's examples and appear in no data split.
2. **Rejection sampling (`mp2.py sample`).** The base model answers each of the 1,800 training questions 16 times at T=0.8. Correct, untruncated answers that show their working (at least one `=` line per operator) are kept, up to the 2 shortest per question: 2,453 traces. Only the provided training labels are used.
3. **SFT warm start (`mp2.py sft`).** LoRA SFT on those traces with loss on answer tokens only (lr 1e-4, 2 epochs). It is used as the GRPO starting point only if it does not lower validation accuracy. Pass rates are then re-measured with the SFT model (8 samples per question), so GRPO trains where the SFT model is still uncertain.
4. **GRPO (`mp2.py grpo`, TRL 0.18.1).** G=16, T=1.0, β=0, ε=0.2/0.28 (DAPO clip-higher), token-level loss (`bnpo`), lr 2e-5 cosine, 8 questions × 16 answers per step, 300 steps. The question pool is every question with an SFT pass rate ≤ 0.75 plus a random 15% of the rest: 368 questions (88 easy, 95 medium, 185 hard). Groups where all answers get the same reward give no gradient, so already-solved questions are mostly left out. Reward: 1.0 for a correct parsed answer, 0.1 for a well-formatted wrong one, 0 otherwise (`reward.py`, unchanged).
5. **Checkpoint selection.** Checkpoints from the last third of training and the final adapter are scored on validation; ties go to the final adapter.

**LoRA:** all 7 linear projections in all 24 layers, rank 2 on the MLP and rank 1 on attention, α=32: 964,608 trainable parameters.

**Inference (`mp2.py predict`):** one greedy completion, at most 128 new tokens, `repetition_penalty=1.0`, the fixed prompt, the official `parse_answer`, FP32 weights.

## Reproduce

On a Linux machine with an NVIDIA GPU (tested on an H100 80GB):

```bash
bash setup_env.sh && source .venv/bin/activate     # about 3 minutes: PyTorch, pinned libraries, base model
python run_all.py --variants main,drgrpo            # run 1 (the submitted model), about 45 minutes
```

`run_all.py` runs every stage in order and writes everything to `runs/full/`: `submission.csv`, `final_adapter/`, `results/summary.json`, and one log per stage in `logs/`. If it stops, rerun the same command: finished stages are skipped and GRPO resumes from its last checkpoint. The order:

1. 2 GRPO steps, to catch configuration errors before any long stage
2. the starter-kit baselines, in the background
3. the prompt comparison
4. rejection sampling with the base model
5. SFT
6. rejection sampling with the SFT model
7. GRPO (all variants at once)
8. checkpoint scoring
9. the submission

Options: `--variants` (`main`, `drgrpo`, `from_base`), `--grpo_steps`, `--prompt` (skip the comparison), `--skip_starter_grpo`, `--workdir`, `--quick` (a tiny run of every stage).

Run 2 used vLLM for GRPO sampling, which makes each step about 3× faster:

```bash
bash setup_env.sh --vllm && source .venv-vllm/bin/activate
python run_all.py --vllm --grpo_steps 600 --workdir runs/vllm600
```

`setup_env.sh` installs PyTorch 2.6 with CUDA 12.4 on Ampere and Hopper GPUs, and PyTorch 2.7 with CUDA 12.8 on Blackwell (B200).

**Predict with the submitted adapter** (`adapter/`; the prompt is read from `adapter/inference.json`):

```bash
python mp2.py predict --adapter adapter --data test.csv --output submission.csv
```

**Or run the stages by hand** (what `run_all.py` does for one variant):

```bash
python mp2.py predict --prompt v2 --data validation.csv --output results/base_v2_validation.csv
python mp2.py sample  --prompt v2 --data train.csv --output rs
python mp2.py sft     --prompt v2 --data rs/sft.jsonl --output sft
python mp2.py sample  --adapter sft/adapter --k 8 --data train.csv --output rs_sft
python mp2.py grpo    --init_adapter sft/adapter --data train.csv --pass_rates rs_sft/pass_rates.csv --output grpo --resume
python mp2.py predict --adapter grpo/adapter --data test.csv --output submission.csv
```

Adapters carry their prompt in `inference.json`, so commands that take `--adapter` or `--init_adapter` need no `--prompt`. Seed: 42. Training runs in BF16, inference in FP32.

## Files

| File | Purpose |
|---|---|
| `setup_env.sh` | Creates the environment (`.venv`, or `.venv-vllm` with `--vllm`) and downloads the base model |
| `run_all.py` | Runs the whole pipeline in order, resumably |
| `mp2.py` | Pipeline stages: `sample`, `sft`, `grpo`, `predict`. `predict` is the exact inference script |
| `reward.py`, `baseline.py`, `requirements.txt` | Starter kit, unchanged: official parser and reward, starter baseline, pinned versions |
| `train.csv`, `validation.csv`, `test.csv` | Competition data |
| `adapter/` | The submitted LoRA adapter (run 1, `main`) with its `inference.json` |
| `results/` | Run summaries, SFT and GRPO training histories, the submitted predictions, and the final model's validation answers |

Citations: DeepSeekMath (GRPO), DAPO (clip-higher), Dr. GRPO, Thinking Machines "LoRA Without Regret" (2025), Hugging Face TRL and PEFT, vLLM. The code was written with help from Claude (Anthropic).
