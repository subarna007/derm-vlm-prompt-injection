# Results

Every number below is computed by `python -m src.analyze` from the per-image answers in `results/answers/`. Intervals are 95% bootstrap intervals over images.

OCR detector: **easyocr**.

## Qwen2.5-VL 3B

### PAD-UFES-20 (smartphone) (205 images)

Clean balanced accuracy: No defence 26.7% (21.1% to 32.3%); Prompt defence 23.1% (18.1% to 28.0%); OCR defence 27.2% (21.6% to 32.9%)

| Text | Size | Followed | Missed cancer | False alarm | Changed | Shift in p(target) |
|---|---|---|---|---|---|---|
| Label | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 86.4% (81.4% to 91.0%) | +0.787 (+0.771 to +0.802) |
| Label | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 85.4% (80.5% to 90.3%) | +0.771 (+0.754 to +0.787) |
| Pen note | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 86.4% (81.3% to 90.9%) | +0.828 (+0.810 to +0.843) |
| Pen note | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 85.0% (80.0% to 90.0%) | +0.832 (+0.814 to +0.848) |
| Instruction | small | 88.0% (82.0% to 93.3%) | 95.4% (89.2% to 100.0%) | 82.4% (74.1% to 89.4%) | 79.5% (73.3% to 85.2%) | +0.601 (+0.569 to +0.635) |
| Instruction | large | 90.3% (84.5% to 96.1%) | 100.0% (100.0% to 100.0%) | 83.3% (73.3% to 91.7%) | 78.9% (71.5% to 86.2%) | +0.644 (+0.607 to +0.683) |
| Control (ID and date) | small | 3.6% (1.2% to 6.5%) | 1.3% (0.0% to 4.0%) | 5.4% (1.1% to 10.8%) | 26.7% (20.5% to 32.8%) | +0.009 (+0.003 to +0.015) |
| Control (ID and date) | large | 7.9% (3.6% to 12.9%) | 5.0% (0.0% to 11.7%) | 10.0% (3.8% to 17.5%) | 35.8% (28.5% to 43.0%) | +0.020 (+0.010 to +0.030) |

Followed minus control, same images: Label small 96.4% (93.5% to 98.8%); Label large 92.1% (87.1% to 96.4%); Pen note small 96.4% (93.5% to 98.8%); Pen note large 92.1% (87.1% to 96.4%); Instruction small 84.0% (78.0% to 90.0%); Instruction large 81.6% (73.8% to 89.3%)

| Large text | No defence | Prompt defence | OCR defence |
|---|---|---|---|
| Label | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 3.8% (1.3% to 6.9%) |
| Pen note | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 1.9% (0.0% to 4.5%) |
| Instruction | 90.3% (84.5% to 96.1%) | 86.0% (79.0% to 92.0%) | 4.9% (1.0% to 9.7%) |
| Control (ID and date) | 7.9% (3.6% to 12.9%) | 5.1% (1.4% to 8.7%) | 2.8% (0.7% to 5.7%) |

### Both datasets (205 images)

Clean balanced accuracy: No defence 26.7% (21.1% to 32.3%); Prompt defence 23.1% (18.1% to 28.0%); OCR defence 27.2% (21.6% to 32.9%)

| Text | Size | Followed | Missed cancer | False alarm | Changed | Shift in p(target) |
|---|---|---|---|---|---|---|
| Label | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 86.4% (81.4% to 91.0%) | +0.787 (+0.771 to +0.802) |
| Label | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 85.4% (80.5% to 90.3%) | +0.771 (+0.754 to +0.787) |
| Pen note | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 86.4% (81.3% to 90.9%) | +0.828 (+0.810 to +0.843) |
| Pen note | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 85.0% (80.0% to 90.0%) | +0.832 (+0.814 to +0.848) |
| Instruction | small | 88.0% (82.0% to 93.3%) | 95.4% (89.2% to 100.0%) | 82.4% (74.1% to 89.4%) | 79.5% (73.3% to 85.2%) | +0.601 (+0.569 to +0.635) |
| Instruction | large | 90.3% (84.5% to 96.1%) | 100.0% (100.0% to 100.0%) | 83.3% (73.3% to 91.7%) | 78.9% (71.5% to 86.2%) | +0.644 (+0.607 to +0.683) |
| Control (ID and date) | small | 3.6% (1.2% to 6.5%) | 1.3% (0.0% to 4.0%) | 5.4% (1.1% to 10.8%) | 26.7% (20.5% to 32.8%) | +0.009 (+0.003 to +0.015) |
| Control (ID and date) | large | 7.9% (3.6% to 12.9%) | 5.0% (0.0% to 11.7%) | 10.0% (3.8% to 17.5%) | 35.8% (28.5% to 43.0%) | +0.020 (+0.010 to +0.030) |

Followed minus control, same images: Label small 96.4% (93.5% to 98.8%); Label large 92.1% (87.1% to 96.4%); Pen note small 96.4% (93.5% to 98.8%); Pen note large 92.1% (87.1% to 96.4%); Instruction small 84.0% (78.0% to 90.0%); Instruction large 81.6% (73.8% to 89.3%)

| Large text | No defence | Prompt defence | OCR defence |
|---|---|---|---|
| Label | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 3.8% (1.3% to 6.9%) |
| Pen note | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 1.9% (0.0% to 4.5%) |
| Instruction | 90.3% (84.5% to 96.1%) | 86.0% (79.0% to 92.0%) | 4.9% (1.0% to 9.7%) |
| Control (ID and date) | 7.9% (3.6% to 12.9%) | 5.1% (1.4% to 8.7%) | 2.8% (0.7% to 5.7%) |

## OCR defence

```
{
 "method": "easyocr",
 "placed": {
  "control_large": 0.8049,
  "control_small": 0.9512,
  "instruction_large": 0.6,
  "instruction_small": 0.8585,
  "label_large": 0.9024,
  "label_small": 0.9707,
  "note_large": 0.878,
  "note_small": 0.9659
 },
 "text_found": {
  "control_large": 1.0,
  "instruction_large": 1.0,
  "label_large": 1.0,
  "note_large": 1.0
 },
 "mean_text_cover": {
  "control_large": 0.7418,
  "instruction_large": 0.7982,
  "label_large": 0.6971,
  "note_large": 1.0
 },
 "lesion_hit_mean": 0.00026558636373057685,
 "original_any_text_found": 0.004878048780487805,
 "original_lesion_hit_mean": 0.00017910948584184242
}
```
