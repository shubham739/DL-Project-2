# DL Project 2: LoRA + GRPO arithmetic reasoning (Qwen2.5-0.5B-Instruct)

## Files
| File | Purpose |
|---|---|
| `project2_grpo_submission1.ipynb` | Colab notebook: runs the full pipeline and produces `submission.csv` |
| `mp2.py` | Pipeline script (`sample`, `sft`, `grpo`, `predict`). `predict` is the exact inference script |
| `reward.py`, `baseline.py`, `requirements.txt` | Starter kit, unchanged (official parser/reward, starter baseline, pinned versions) |
| `train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv` | Competition data (from the starter kit) |
| `starter_kit/` | Original starter notebook and README, for reference |

## Method (submission 1)
1. **Fixed two-shot chat prompt.** The prompt includes two worked examples taken from the project PDF; neither appears in any data split. On the frozen model this raises validation accuracy from about 43% (starter prompt) to about 92%, because the model copies the short step-per-line format.
2. **Rejection sampling (`sample`).** The base model answers each training question 16 times at T=0.8. Correct, untruncated completions are kept (the 2 shortest per question), and a per-question pass rate is recorded. Only the provided training labels are used.
3. **SFT warm start (`sft`).** LoRA SFT on the model's own correct traces, with loss on completion tokens only (lr 1e-4, 2 epochs). It is used as the GRPO starting point only if it does not lower validation accuracy.
4. **GRPO (`grpo`, TRL 0.18.1).** G=16, T=1.0, β=0, ε=0.2/0.28 (DAPO clip-higher), token-level loss (`bnpo`), lr 2e-5 cosine, 8 questions × 16 completions per step, 300 steps. Training uses questions with base pass rate ≤ 0.75, plus a random 15% of the rest, because groups where every completion gets the same reward have zero advantage.
5. **Checkpoint selection.** Every 50-step checkpoint is evaluated on validation and the best is submitted.

**LoRA:** all 7 linear projections in all 24 layers, rank 2 on the MLP and rank 1 on attention, α=32, giving **964,608 trainable parameters** (cap: 1,000,000).

**Inference:** one greedy completion, at most 128 new tokens, `repetition_penalty=1.0`, fixed prompt, official `parse_answer`. The model computes every answer.

## Reproduce
```bash
pip install -r requirements.txt
python mp2.py predict --data validation.csv --output results/base_v1_validation.csv
python mp2.py sample  --data train.csv --output rs
python mp2.py sft     --data rs/sft.jsonl --output sft
python mp2.py predict --adapter sft/adapter --output results/sft_validation.csv
python mp2.py grpo    --init_adapter sft/adapter --pass_rates rs/pass_rates.csv --output grpo
python mp2.py predict --adapter grpo/adapter --data test.csv --output submission.csv
```
Seed: 42. GPU: A100, BF16.

Citations: DeepSeekMath (GRPO), DAPO (clip-higher), Dr. GRPO, Thinking Machines "LoRA Without Regret" (2025), Hugging Face TRL/PEFT. The code was written with help from Claude (Anthropic).
