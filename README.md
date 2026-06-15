# COVID-19 CT Scan Classification (3-class)

Transfer-learning pipeline that classifies chest CT slices into **Normal, Pneumonia, and COVID-19**, with honest per-class evaluation. Written up as a 5-page paper and presented at the **Bay Area Frontier Research Club (Stanford), Apr 2026**.

[Paper (PDF)](paper.pdf) · [Notebook](covid_ct_classification.ipynb)

---

## Result (held-out test set, 1,659 slices)
- **84.7% accuracy**, macro **F1 0.845** (MobileNetV2, ImageNet-pretrained)
- Per-class recall: **Normal 0.95 · COVID-19 0.88 · Pneumonia 0.73**
- The per-class asymmetry is more informative than the headline: Pneumonia **precision 0.98** but **recall 0.73** - the model defaults to COVID-19 when uncertain, a textbook signature of a decision boundary dominated by ground-glass-opacity cues.
- 3-fold cross-validation confirms the single-split number is stable (within ~1 point).

## Approach
- **Dataset:** COVIDx CT-3A (Kaggle), stratified subsample (~14k train / 1,659 test) to keep training tractable on a single T4 GPU
- **Model:** MobileNetV2 frozen feature extractor + small regularized head (GlobalAvgPool, dropout 0.4, dense 256, batch norm, softmax)
- **Training:** two-phase transfer learning (train head on frozen base, then fine-tune top 40 layers at lr 1e-5), inverse-frequency class weights, conservative medical-appropriate augmentation
- **Validation:** 3-fold CV + a short hyperparameter sweep (epistemic, not performance-boosting)
- The notebook also explores an **EfficientNetB0** variant as an optimization.

## Honest limitations (from the paper)
- **Single-source data** (site-specific confounder risk); **slice-level**, not scan-level; **subsample bias** (COVID-19 reduced ~50x vs source); **no Grad-CAM** explainability
- What would move the number, ranked: full ~350k dataset (the train/val gap says this is the binding constraint), heavier backbone, scan-level aggregation, lung segmentation
- The goal was not to beat SOTA. It was an end-to-end, explainable, **honestly measured** pipeline on a public benchmark.

## Files
- `paper.pdf` - 5-page writeup: methodology, results, and a frank discussion of the gap between a reasonable test number and a clinically meaningful one
- `covid_ct_classification.ipynb` - end-to-end training + evaluation (preprocessing, augmentation, two-phase transfer, CV, evaluation)

## Reproduce
Open the notebook in Colab (GPU runtime), upload your `kaggle.json`, run top to bottom. The dataset (COVIDx CT-3A) is pulled from Kaggle in the first cells.

---
Sanmati Sawalwade · [Portfolio](https://sanmati1997.github.io) · [LinkedIn](https://linkedin.com/in/sanmati-sawalwade) · sawalwade.s@northeastern.edu
