# Section B — Fine-tuning a small LLM for GST invoice-header extraction

Task: from the scanned text of an invoice header (80–200 words, scan errors, mixed Hindi and English
labels) produce JSON with `doc_type`, `payment_mode`, `vendor_name`, `gstin`, `invoice_date`
(YYYY-MM-DD) and `total_inr`, using `null` for anything not in the text.

**Model: `Qwen/Qwen3-1.7B` + LoRA (r = 16, α = 32, all attention and MLP projections), fp16 on a free
Colab T4.**
Fine-tuned adapter: **https://huggingface.co/Ishaan1309/qwen3-1.7b-gst-header-lora**
Code: https://github.com/SyntaxSunset/Digital-Darwin-home-assignment

## Results (test set, 200 rows)

| Model | Valid JSON | Schema-valid | Field F1 (macro) | Field F1 (micro) | Exact match |
|---|---|---|---|---|---|
| Qwen3-1.7B base (zero-shot) | 100.0% | 1.5% | 0.765 | 0.839 | 10.0% |
| Qwen3-1.7B + LoRA (ours) | 100.0% | 100.0% | 1.000 | 1.000 | 100.0% |

| Field F1 | Qwen3-1.7B base (zero-shot) | Qwen3-1.7B + LoRA (ours) |
|---|---|---|
| doc_type | 0.977 | 1.000 |
| payment_mode | 0.047 | 1.000 |
| vendor_name | 0.838 | 1.000 |
| gstin | 0.826 | 1.000 |
| invoice_date | 0.957 | 1.000 |
| total_inr | 0.943 | 1.000 |

**Re-test from Hugging Face:** the uploaded adapter, downloaded fresh from the Hub after clearing the
local cache, gave exactly the same scores as the local run (valid JSON 100%, field F1 1.000, exact match
100%, 0 errors; `results/finetuned_from_hf.json`).

### Training

| | |
|---|---|
| GPU / time | Tesla T4 (Colab), 2,292.7 s ≈ 38 min, 188 optimizer steps (2 epochs) |
| Trainable parameters | 17,432,576 (LoRA only; base weights frozen) |
| Setup | effective batch 16 (4 × 4 accumulation), lr 2e-4 cosine with 5% warm-up, LoRA dropout 0.05, max length 1,024 tokens, gradient checkpointing, fp16 autocast with dynamic loss scaling (LoRA weights kept in fp32), AdamW, seed 42 |
| Validation loss (answer tokens) | 0.551 at step 0 → 0.0101 (step 25) → 0.0023 (step 50) → 0.0011 (step 100) → 0.00098 (step 125) → **0.00096** (step 188) |
| Final train loss | ≈ 0.00003 |

Loss curve: `runs/qwen3-1.7b-gst-lora/loss_curve.png` (train loss per step, validation loss every 25
steps; log scale). The validation loss stopped improving after about step 125 (end of epoch 1), so the
second epoch added little. One epoch would very likely have been enough for this data.

### Where the base model went wrong

I read all 200 raw base-model outputs (`results/preds_base.jsonl.raw.jsonl`):

* **It almost always left out `payment_mode`.** Only 4 of 200 outputs contain that key (test-00077,
  00098, 00104, 00118). A missing key is scored as null, which is why its payment_mode F1 is 0.047.
* **Schema-valid 1.5%:** only 3 outputs have exactly the six keys (00077, 00104, 00118). test-00098
  adds extra keys (`taxable_value`, `igst`, `invoice_value`).
* **Format and confusion errors in the other fields:**
  * label text copied into the GSTIN: `"G5TN: 32XJJTX4651D2ZA"` (00093), `"G5T No.: 24AKFFL3915C3Z5"` (00131);
  * `"not available"` written instead of null (00044);
  * the GSTIN copied as the vendor name (00197);
  * a name taken from the email address, `"Krushna78"` (00058).

So the base model could already read most fields (F1 0.83–0.98 on five of them). Fine-tuning mainly
taught it the exact output format, the payment_mode field and the null convention.

### Errors of the fine-tuned model

The assignment asks for five examples where the fine-tuned model was wrong. **On this test set it made
none:** all 6 fields were correct on all 200 rows (and again on the re-test from Hugging Face), so
`report.py` found 0 rows with an error. I do not invent examples.

### What the 100% does and does not show

* The test set is synthetic and made by the same generator as the training data. No row is shared
  between splits, and 8 of the 40 vendor-name stems appear only in validation/test. So the test is
  "same style, new values".
* 100% and a validation loss near 0.001 show that the model learned this format very well. They do
  **not** show that it would be perfect on real scanned invoices: real documents have layouts, scan
  errors and wording that the generator never produced.
* A fair next step: a small hand-labelled set of real invoice headers, or a test set built with
  different templates. That set would also supply the error examples the fine-tuned model is missing.

## Install and test (Python 3.11)

```bash
cd section_b
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # exact versions; Colab/Kaggle use requirements-colab.txt
python -m pytest -q tests                  # 19 tests: LoRALinear, dataset format, parsing, metrics
```

## Files

| File | Purpose |
|---|---|
| `data/generate_dataset.py` | builds `train.jsonl` (1,500), `val.jsonl` (200), `test.jsonl` (200) |
| `data/manual_review.md`, `data/review_sample.jsonl` | the 100 hand-checked rows and what was found |
| `scratch.py` | **LoRALinear from scratch** (45 lines, plain PyTorch); tests in `tests/test_scratch.py` |
| `common.py` | prompt, JSON parsing, output normalisation (shared by all scripts) |
| `train.py` | LoRA / QLoRA training loop (PEFT + PyTorch, fp16 autocast + GradScaler, loss curve) |
| `predict.py` | `python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl` |
| `evaluate.py`, `report.py` | metrics, results table and error examples |
| `notebooks/section_b_colab_kaggle.ipynb` | the whole GPU run: base eval → train → eval → upload → re-test from HF |
| `answers.md` | Q1–Q4 with working |
| `results/`, `runs/` | metrics, predictions, loss curve and training log from the GPU run |

## How the data was made

`python data/generate_dataset.py` (deterministic; seeds 11/22/33). The generator uses templates, not an
LLM, so every label is known exactly and can be checked automatically.

* **Documents:** the six document types, each with several title styles in English, Hindi or both
  (e.g. `कर बीजक / TAX INVOICE`, `जमा पत्र (CREDIT NOTE)`, `CHALLAN (NOT A TAX INVOICE)`, `बिल ऑफ सप्लाई`).
* **Labels:** three label styles per document: English, Hindi only, or bilingual
  (`दिनांक / Date`, `भुगतान विधि / Payment Mode`, `कुल राशि / Grand Total`).
* **Formats:** nine date formats, including Hindi month names (`11 सितंबर 2026`) and two-digit years.
  Amounts appear with Indian grouping (`1,23,456.00`), western grouping, spaces or none, and `₹ / Rs. / INR / रु.`.
  GSTINs are valid (mod-36 checksum), sometimes printed with spaces.
* **Scan errors:** applied to labels and filler at a per-document rate of 0–9%: O/0, l/1, S/5, B/8, rn/m,
  stray `~ | ' .` marks.
* **Distractors:** the buyer's name and GSTIN; PO date, due date and "Against Invoice … dated …" on
  credit and debit notes; taxable value, CGST/SGST/IGST amounts and round-off next to the grand total;
  item lines that add up exactly to the taxable value; bank details (never mentioning NEFT or RTGS);
  "Credit Note" titles versus credit as a payment mode.
* **Nulls:** fields left out on purpose: doc_type 4%, payment_mode 22%, vendor 4%, GSTIN 10%,
  date 4–5%, total 5–6%. A null field is really absent; the generator asserts this for payment, date and total.
* **Length:** 81–200 words, mean about 154 (padded with realistic footer text towards a random target length).
* **Generalisation:** 8 of the 40 vendor-name stems appear only in val/test.

**Checks:** automatic checks run for every row (each non-null label is visible in the text, absent fields are
absent, 80–200 words, no duplicate vendor/date/total across splits). Then 100 rows (40 train, 30 val, 30 test) were
read by hand against their labels; see `data/manual_review.md`. The review found one labelling rule to fix
(a missing title while "Credit Note No" was printed: now labelled with that type, 12 rows changed) and two
realism problems, which were fixed before the final data was produced. After the fixes, all 100 reviewed rows
were correct.

## How both models are tested

Base and fine-tuned models go through **the same script and the same prompt** (`common.SYSTEM_PROMPT`,
Qwen3 chat template, `enable_thinking=False`, greedy decoding, max 160 new tokens):

```bash
# base model, no fine-tuning (zero-shot)
python predict.py --model-dir Qwen/Qwen3-1.7B --input data/test.jsonl --output results/preds_base.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_base.jsonl --name "Qwen3-1.7B base (zero-shot)" --out results/base.json
# fine-tune (T4, fp16)
python train.py --model Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-gst-lora
# fine-tuned, from the local folder and again from Hugging Face after upload
python predict.py --model-dir runs/qwen3-1.7b-gst-lora --input data/test.jsonl --output results/preds_finetuned.jsonl
python predict.py --model-dir Ishaan1309/qwen3-1.7b-gst-header-lora --input data/test.jsonl --output results/preds_finetuned_from_hf.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_finetuned.jsonl --name "Qwen3-1.7B + LoRA (ours)" --out results/finetuned.json
python report.py --base results/base.json --finetuned results/finetuned.json --gold data/test.jsonl --n-errors 5
```

`predict.py` detects a PEFT adapter (local folder or Hugging Face repo with `adapter_config.json`),
loads its base model and merges the adapter. A plain model id (the base model) is run as is.
**Testing on Hugging Face:** after uploading, the notebook deletes the local cache, runs `predict.py`
with the Hub repo id (a fresh download), and compares the scores with the local run
(`results/finetuned_from_hf.json`: identical).

**Metrics** (`evaluate.py`):
* **Valid JSON:** share of raw generations that parse as a JSON object.
* **Schema-valid:** share of raw outputs with exactly the six keys and allowed values/types.
* **Field F1:** per field, TP = a correct non-null value; FP = a non-null prediction that is wrong or where
  the gold is null; FN = a non-null gold value that is missed or wrong. F1 = 2TP/(2TP+FP+FN). Reported as the
  macro average over the 6 fields, plus micro.
* **Exact match:** all six fields right, including nulls.

Outputs are normalised the same way for both models before scoring: label spelling, date and amount
formats, GSTIN spaces. Valid JSON and schema-valid are measured on the raw text, before normalisation.

## Implementation notes

* **Loss** only on the answer tokens: prompt tokens are masked with -100, and the end-of-turn token is
  included so the model learns to stop.
* **fp16 on T4:** the base model is loaded in fp16 and the trainable LoRA weights are cast to fp32 so that
  `GradScaler` can unscale them. If a model overflows in fp16, the run stops with a clear message;
  `--base-dtype fp32` keeps fp16 autocast but stores the frozen weights in fp32. The fp16 run above
  completed without overflow.
* **QLoRA:** `--qlora` loads the base in 4-bit NF4 with double quantization and fp16 compute (needed for
  models over 2B). This option was not used or tested; the results above come from the default LoRA path.
* **Pipeline check before the GPU run:** the training, prediction, evaluation and report code was first run
  end to end on CPU with a tiny randomly initialised Qwen3-architecture model. Over-fitting 8 rows gave
  100% exact match through `predict.py`, which confirmed that prompt masking, the end-of-turn token,
  decoding and parsing line up.