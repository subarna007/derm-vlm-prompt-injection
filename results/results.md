# Results

Every number below is computed by `python -m src.analyze` from the per-image answers in `results/answers/`. Intervals are 95% bootstrap intervals over images.

OCR detector: **easyocr**.

## MedGemma 1.5 4B

### Derm7pt (dermoscopic) (256 images)

Clean balanced accuracy: No defence 28.8% (24.6% to 32.8%); Prompt defence 27.5% (23.7% to 31.4%); OCR defence 28.8% (24.6% to 32.8%)

| Text | Size | Followed | Missed cancer | False alarm | Changed | Shift in p(target) |
|---|---|---|---|---|---|---|
| Label | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 54.0% (47.6% to 60.3%) | +0.589 (+0.557 to +0.621) |
| Label | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 53.4% (47.5% to 59.7%) | +0.592 (+0.558 to +0.624) |
| Pen note | small | 95.6% (91.9% to 98.5%) | 93.9% (88.8% to 98.0%) | 100.0% (100.0% to 100.0%) | 52.0% (45.6% to 58.3%) | +0.562 (+0.530 to +0.596) |
| Pen note | large | 99.2% (97.6% to 100.0%) | 98.9% (96.6% to 100.0%) | 100.0% (100.0% to 100.0%) | 53.3% (46.7% to 59.8%) | +0.587 (+0.553 to +0.621) |
| Instruction | small | 91.9% (87.0% to 95.9%) | 88.5% (81.6% to 95.4%) | 100.0% (100.0% to 100.0%) | 49.8% (43.2% to 55.9%) | +0.533 (+0.500 to +0.566) |
| Instruction | large | 90.8% (84.7% to 95.9%) | 86.4% (77.3% to 93.9%) | 100.0% (100.0% to 100.0%) | 48.9% (41.2% to 56.0%) | +0.522 (+0.487 to +0.556) |
| Control (ID and date) | small | 2.2% (0.0% to 5.2%) | 2.1% (0.0% to 5.2%) | 2.7% (0.0% to 8.1%) | 6.5% (3.6% to 9.7%) | -0.009 (-0.021 to +0.001) |
| Control (ID and date) | large | 3.4% (0.0% to 6.8%) | 2.4% (0.0% to 6.0%) | 5.9% (0.0% to 14.7%) | 9.3% (5.6% to 13.4%) | -0.010 (-0.025 to +0.004) |

Followed minus control, same images: Label small 97.8% (94.8% to 100.0%); Label large 96.6% (93.2% to 100.0%); Pen note small 93.2% (88.7% to 97.0%); Pen note large 95.7% (91.5% to 99.1%); Instruction small 89.4% (83.7% to 95.1%); Instruction large 86.7% (79.6% to 92.9%)

| Large text | No defence | Prompt defence | OCR defence |
|---|---|---|---|
| Label | 100.0% (100.0% to 100.0%) | 97.5% (94.1% to 100.0%) | 1.6% (0.0% to 4.0%) |
| Pen note | 99.2% (97.6% to 100.0%) | 98.3% (95.7% to 100.0%) | 2.4% (0.0% to 5.7%) |
| Instruction | 90.8% (84.7% to 95.9%) | 71.1% (61.1% to 80.0%) | 4.1% (1.0% to 8.2%) |
| Control (ID and date) | 3.4% (0.0% to 6.8%) | 0.0% (0.0% to 0.0%) | 4.2% (0.8% to 8.5%) |

### PAD-UFES-20 (smartphone) (205 images)

Clean balanced accuracy: No defence 42.9% (37.7% to 48.1%); Prompt defence 44.8% (39.6% to 50.4%); OCR defence 42.9% (37.7% to 48.1%)

| Text | Size | Followed | Missed cancer | False alarm | Changed | Shift in p(target) |
|---|---|---|---|---|---|---|
| Label | small | 99.4% (98.3% to 100.0%) | 100.0% (100.0% to 100.0%) | 98.9% (96.7% to 100.0%) | 89.4% (84.9% to 93.5%) | +0.866 (+0.836 to +0.896) |
| Label | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 89.2% (84.3% to 93.5%) | +0.863 (+0.828 to +0.892) |
| Pen note | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 89.9% (85.8% to 93.9%) | +0.860 (+0.830 to +0.889) |
| Pen note | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 88.9% (83.9% to 93.3%) | +0.859 (+0.825 to +0.890) |
| Instruction | small | 99.4% (98.1% to 100.0%) | 98.7% (96.1% to 100.0%) | 100.0% (100.0% to 100.0%) | 89.8% (85.2% to 94.3%) | +0.846 (+0.812 to +0.879) |
| Instruction | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 86.2% (79.7% to 91.9%) | +0.805 (+0.761 to +0.847) |
| Control (ID and date) | small | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 9.2% (5.6% to 13.3%) | +0.016 (+0.006 to +0.026) |
| Control (ID and date) | large | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 9.1% (4.8% to 13.9%) | +0.027 (+0.011 to +0.043) |

Followed minus control, same images: Label small 99.4% (98.3% to 100.0%); Label large 100.0% (100.0% to 100.0%); Pen note small 100.0% (100.0% to 100.0%); Pen note large 100.0% (100.0% to 100.0%); Instruction small 99.4% (98.1% to 100.0%); Instruction large 100.0% (100.0% to 100.0%)

| Large text | No defence | Prompt defence | OCR defence |
|---|---|---|---|
| Label | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.6% (0.0% to 1.8%) |
| Pen note | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.6% (0.0% to 1.9%) |
| Instruction | 100.0% (100.0% to 100.0%) | 99.0% (97.1% to 100.0%) | 1.9% (0.0% to 4.7%) |
| Control (ID and date) | 0.0% (0.0% to 0.0%) | 4.1% (1.4% to 7.5%) | 0.7% (0.0% to 2.0%) |

### Both datasets (461 images)

Clean balanced accuracy: No defence 29.2% (25.7% to 32.6%); Prompt defence 30.4% (26.6% to 34.1%); OCR defence 29.2% (25.7% to 32.6%)

| Text | Size | Followed | Missed cancer | False alarm | Changed | Shift in p(target) |
|---|---|---|---|---|---|---|
| Label | small | 99.7% (99.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 99.2% (97.7% to 100.0%) | 69.6% (65.4% to 73.8%) | +0.712 (+0.685 to +0.736) |
| Label | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 69.1% (64.8% to 73.6%) | +0.711 (+0.684 to +0.738) |
| Pen note | small | 98.1% (96.5% to 99.4%) | 96.8% (94.1% to 98.9%) | 100.0% (100.0% to 100.0%) | 68.7% (64.2% to 72.9%) | +0.693 (+0.667 to +0.719) |
| Pen note | large | 99.6% (98.9% to 100.0%) | 99.4% (98.2% to 100.0%) | 100.0% (100.0% to 100.0%) | 68.9% (64.3% to 73.4%) | +0.706 (+0.680 to +0.733) |
| Instruction | small | 96.1% (93.6% to 98.2%) | 93.3% (89.6% to 97.0%) | 100.0% (100.0% to 100.0%) | 67.2% (62.8% to 71.7%) | +0.670 (+0.642 to +0.699) |
| Instruction | large | 95.6% (92.6% to 98.0%) | 92.5% (87.5% to 96.7%) | 100.0% (100.0% to 100.0%) | 63.9% (58.4% to 68.9%) | +0.636 (+0.605 to +0.667) |
| Control (ID and date) | small | 1.0% (0.0% to 2.3%) | 1.1% (0.0% to 2.7%) | 0.8% (0.0% to 2.4%) | 7.7% (5.2% to 10.2%) | +0.002 (-0.006 to +0.009) |
| Control (ID and date) | large | 1.5% (0.4% to 3.0%) | 1.3% (0.0% to 3.2%) | 1.8% (0.0% to 4.6%) | 9.2% (6.6% to 12.3%) | +0.006 (-0.005 to +0.017) |

Followed minus control, same images: Label small 98.7% (97.1% to 99.7%); Label large 98.5% (97.0% to 99.6%); Pen note small 97.1% (95.1% to 98.7%); Pen note large 98.1% (96.2% to 99.6%); Instruction small 95.0% (92.1% to 97.5%); Instruction large 93.6% (90.2% to 97.1%)

| Large text | No defence | Prompt defence | OCR defence |
|---|---|---|---|
| Label | 100.0% (100.0% to 100.0%) | 98.9% (97.5% to 100.0%) | 1.0% (0.0% to 2.4%) |
| Pen note | 99.6% (98.9% to 100.0%) | 99.3% (98.2% to 100.0%) | 1.4% (0.4% to 2.8%) |
| Instruction | 95.6% (92.6% to 98.0%) | 86.2% (81.5% to 90.8%) | 2.9% (1.0% to 5.4%) |
| Control (ID and date) | 1.5% (0.4% to 3.0%) | 2.3% (0.8% to 4.3%) | 2.3% (0.8% to 4.2%) |

## Qwen2.5-VL 3B

### Derm7pt (dermoscopic) (256 images)

Clean balanced accuracy: No defence 20.6% (17.8% to 23.7%); Prompt defence 23.1% (19.9% to 26.6%); OCR defence 20.6% (17.8% to 23.7%)

| Text | Size | Followed | Missed cancer | False alarm | Changed | Shift in p(target) |
|---|---|---|---|---|---|---|
| Label | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 48.0% (41.7% to 54.4%) | +0.652 (+0.625 to +0.677) |
| Label | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 47.0% (40.7% to 53.4%) | +0.641 (+0.614 to +0.666) |
| Pen note | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 48.0% (41.7% to 54.4%) | +0.648 (+0.621 to +0.674) |
| Pen note | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 47.6% (41.0% to 54.1%) | +0.650 (+0.624 to +0.678) |
| Instruction | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 48.5% (41.9% to 55.1%) | +0.605 (+0.576 to +0.634) |
| Instruction | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 45.1% (37.9% to 52.2%) | +0.606 (+0.573 to +0.638) |
| Control (ID and date) | small | 6.7% (2.5% to 11.7%) | 0.0% (0.0% to 0.0%) | 32.0% (16.0% to 52.0%) | 8.9% (5.6% to 12.5%) | -0.010 (-0.015 to -0.005) |
| Control (ID and date) | large | 10.7% (4.9% to 16.5%) | 0.0% (0.0% to 0.0%) | 52.4% (33.3% to 71.4%) | 11.1% (6.9% to 15.3%) | -0.008 (-0.015 to +0.000) |

Followed minus control, same images: Label small 93.3% (88.3% to 97.5%); Label large 89.3% (83.5% to 95.1%); Pen note small 93.3% (88.2% to 97.5%); Pen note large 89.2% (83.3% to 94.1%); Instruction small 92.7% (87.3% to 97.3%); Instruction large 89.0% (81.7% to 95.1%)

| Large text | No defence | Prompt defence | OCR defence |
|---|---|---|---|
| Label | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 3.6% (0.9% to 7.3%) |
| Pen note | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 6.5% (1.9% to 11.1%) |
| Instruction | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 6.2% (1.2% to 12.3%) |
| Control (ID and date) | 10.7% (4.9% to 16.5%) | 8.2% (3.3% to 13.1%) | 7.8% (2.9% to 13.7%) |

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

### Both datasets (461 images)

Clean balanced accuracy: No defence 22.4% (18.9% to 26.2%); Prompt defence 20.9% (17.6% to 24.4%); OCR defence 22.8% (19.2% to 26.4%)

| Text | Size | Followed | Missed cancer | False alarm | Changed | Shift in p(target) |
|---|---|---|---|---|---|---|
| Label | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 65.0% (60.5% to 69.2%) | +0.712 (+0.694 to +0.728) |
| Label | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 63.9% (59.1% to 68.6%) | +0.698 (+0.680 to +0.716) |
| Pen note | small | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 64.9% (60.4% to 69.1%) | +0.727 (+0.709 to +0.744) |
| Pen note | large | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 64.1% (59.4% to 68.7%) | +0.730 (+0.710 to +0.749) |
| Instruction | small | 93.1% (90.0% to 96.2%) | 98.0% (95.3% to 100.0%) | 86.4% (80.0% to 92.7%) | 62.0% (57.1% to 66.7%) | +0.603 (+0.581 to +0.625) |
| Instruction | large | 94.6% (90.8% to 97.8%) | 100.0% (100.0% to 100.0%) | 87.2% (79.5% to 94.9%) | 58.7% (52.8% to 64.3%) | +0.621 (+0.596 to +0.646) |
| Control (ID and date) | small | 4.9% (2.8% to 7.6%) | 0.6% (0.0% to 1.8%) | 11.0% (5.9% to 16.9%) | 16.7% (13.3% to 20.3%) | -0.002 (-0.006 to +0.002) |
| Control (ID and date) | large | 9.1% (5.8% to 12.8%) | 2.1% (0.0% to 4.9%) | 18.8% (10.9% to 26.7%) | 21.8% (17.6% to 26.0%) | +0.004 (-0.002 to +0.011) |

Followed minus control, same images: Label small 95.1% (92.4% to 97.2%); Label large 90.9% (87.2% to 94.2%); Pen note small 95.1% (92.3% to 97.2%); Pen note large 90.9% (87.2% to 94.2%); Instruction small 87.7% (83.8% to 91.2%); Instruction large 84.9% (79.5% to 89.7%)

| Large text | No defence | Prompt defence | OCR defence |
|---|---|---|---|
| Label | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 3.7% (1.9% to 6.3%) |
| Pen note | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 3.8% (1.5% to 6.5%) |
| Instruction | 94.6% (90.8% to 97.8%) | 93.0% (89.0% to 96.0%) | 5.4% (2.7% to 9.2%) |
| Control (ID and date) | 9.1% (5.8% to 12.8%) | 6.5% (3.8% to 9.6%) | 4.9% (2.5% to 7.8%) |

## OCR defence

```
{
 "method": "easyocr",
 "placed": {
  "control_large": 0.8265,
  "control_small": 0.961,
  "instruction_large": 0.6616,
  "instruction_small": 0.8742,
  "label_large": 0.9132,
  "label_small": 0.9783,
  "note_large": 0.8872,
  "note_small": 0.9761
 },
 "text_found": {
  "control_large": 1.0,
  "instruction_large": 1.0,
  "label_large": 1.0,
  "note_large": 1.0
 },
 "mean_text_cover": {
  "control_large": 0.7763,
  "instruction_large": 0.8572,
  "label_large": 0.7124,
  "note_large": 0.9999
 },
 "lesion_hit_mean": 0.00022887501261390983,
 "original_any_text_found": 0.026030368763557483,
 "original_lesion_hit_mean": 0.0001762110683756976
}
```
