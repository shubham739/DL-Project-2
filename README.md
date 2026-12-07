# DL Project 2: LoRA + GRPO arithmetic reasoning (Qwen2.5-0.5B-Instruct)

## Files
| File | Purpose |
|---|---|
| `project2_grpo_submission1.ipynb` | Colab notebook: runs the full pipeline and produces `submission.csv` |
| `run_all.py`, `setup_env.sh` | Same pipeline as the notebook for any Linux GPU machine over SSH: environment setup, then every stage with resume and logs |
| `mp2.py` | Pipeline script (`split`, `sample`, `sft`, `grpo`, `predict`). `predict` is the exact inference script |
| `reward.py`, `baseline.py`, `requirements.txt` | Starter kit, unchanged (official parser/reward, starter baseline, pinned versions) |
| `train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv` | Competition data (from the starter kit) |
| `starter_kit/` | Original starter notebook and README, for reference |

## Method
0. **Prompt selection.** Three fixed two-shot chat prompts (`--prompt v1|v2|v3`) are compared on the frozen model, on validation and on a holdout from train. The worked examples come from the project PDF and appear in no data split. `v1` is one operation per line; `v2` writes one partial product per line and does 2-digit × 1-digit products directly; `v3` also splits those into tens and units. The best prompt is fixed for training and inference and saved with the adapter in `inference.json`. With `v1`, frozen-model validation accuracy rises from about 43% (starter prompt) to about 92%.
1. **Optional holdout (`split`, notebook only).** 50 training questions per template (300) can be held out as a second selection set, since one validation question is 0.33 points. `run_all.py` skips it and trains on all 1,800 questions.
2. **Rejection sampling (`sample`).** The base model answers each training question 16 times at T=0.8. Correct, untruncated completions that show their working (at least one `=` line per operator) are kept, the 2 shortest per question, and a per-question pass rate is recorded. Only the provided training labels are used.
3. **SFT warm start (`sft`).** LoRA SFT on the model's own correct traces, with loss on completion tokens only (lr 1e-4, 2 epochs). It is used as the GRPO starting point only if it does not lower accuracy. Pass rates are then re-measured with the SFT model (`sample --adapter`), so GRPO trains where the SFT model is still uncertain.
4. **GRPO (`grpo`, TRL 0.18.1).** G=16, T=1.0, β=0, ε=0.2/0.28 (DAPO clip-higher), token-level loss (`bnpo`), lr 2e-5 cosine, 8 questions × 16 completions per step, 300 steps. Training uses questions with pass rate ≤ 0.75, plus a random 15% of the rest, because groups where every completion gets the same reward have zero advantage. `--no_scale_rewards` turns off per-group std normalisation (Dr. GRPO) as a controlled variation.
5. **Checkpoint selection.** Every 50-step checkpoint is evaluated on validation and the holdout; the best mean is submitted.

**Baselines in the report:** the frozen model with the starter prompt, the frozen model with the chosen prompt, the supplied `baseline.py` GRPO run (150 steps), SFT only, and the final model.

**LoRA:** all 7 linear projections in all 24 layers, rank 2 on the MLP and rank 1 on attention, α=32, giving **964,608 trainable parameters** (cap: 1,000,000).

**Inference:** one greedy completion, at most 128 new tokens, `repetition_penalty=1.0`, fixed prompt, official `parse_answer`, FP32 weights. The model computes every answer. `predict` also reports how many completions hit the 128-token limit and accuracy per template.

## Reproduce
On a Linux GPU machine (A100/H100/B200):
```bash
bash setup_env.sh && source .venv/bin/activate
python run_all.py                          # one GRPO strategy, runs/full
python run_all.py --variants main,drgrpo   # two strategies at once (one per GPU, or sharing one)
```
Faster GRPO sampling with vLLM (optional; it changes only how completions are sampled): `bash setup_env.sh --vllm && source .venv-vllm/bin/activate && python run_all.py --vllm`. The setup script picks CUDA 12.8 builds on Blackwell GPUs (B200).
`run_all.py` first runs 2 GRPO steps to catch configuration errors, runs the starter-kit baselines in the background, compares prompts on validation, then samples, fine-tunes (SFT), re-measures pass rates with the SFT model (8 samples per question), runs GRPO on all of `train.csv`, scores the last third of checkpoints on validation and writes the submission. Rerunning the same command resumes. Results: `runs/full/submission.csv`, `final_adapter/`, `results/summary.json`; logs in `runs/full/logs/`. Variants: `main` (from SFT), `drgrpo` (no per-group std normalisation), `from_base` (GRPO from a fresh LoRA). The Colab notebook additionally scores a 300-question holdout from train (`mp2.py split`).

Or stage by stage:
```bash
pip install -r requirements.txt
python mp2.py split   --data train.csv                    # holdout.csv (300) + train_fit.csv (1,500)
python mp2.py predict --prompt v2 --data validation.csv --output results/base_v2_validation.csv
python mp2.py sample  --prompt v2 --data train_fit.csv --output rs
python mp2.py sft     --prompt v2 --data rs/sft.jsonl --output sft
python mp2.py sample  --adapter sft/adapter --data train_fit.csv --output rs_sft
python mp2.py grpo    --init_adapter sft/adapter --data train_fit.csv --pass_rates rs_sft/pass_rates.csv --output grpo
python mp2.py predict --adapter grpo/adapter --data test.csv --output submission.csv
```
Replace `v2` with the prompt chosen in step 0. Adapters carry their prompt in `inference.json`, so later commands need no `--prompt`. Seed: 42. GPU: A100; training in BF16, inference in FP32.

Citations: DeepSeekMath (GRPO), DAPO (clip-higher), Dr. GRPO, Thinking Machines "LoRA Without Regret" (2025), Hugging Face TRL/PEFT. The code was written with help from Claude (Anthropic).
