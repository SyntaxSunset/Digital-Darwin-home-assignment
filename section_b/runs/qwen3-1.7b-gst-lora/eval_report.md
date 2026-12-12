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

## Fine-tuned model errors (0 of 200 rows have at least one wrong field)

Wrong fields: 
