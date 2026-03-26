# Emotion Classification in Song Lyrics

## Project Overview
This project compares a Lexical model (TF-IDF + XGBoost) and a Contextual model (DistilBERT) for emotion classification using the GoEmotions dataset (mapped to 7 Ekman emotions). It also includes a case study analyzing Imagine Dragons lyrics.

## Files Included
* Python scripts for data processing, baseline training, DistilBERT fine-tuning, and lyric inference.
* `emotions.txt` and `ekman_mapping.json` for label conversion.
* Output figures (`.png`) showing model comparisons and the lyrical emotion profile.

## Key Results
* **Baseline (TF-IDF):** Macro F1 = 0.49
* **DistilBERT:** Macro F1 = 0.62
* **Case Study:** Line-by-line lyric analysis revealed extreme "contextual sparsity," resulting in 65.7% Neutral predictions. This highlights the limitations of sentence-level tokenization on cross-sentence poetic texts.

*(Note: Model weights and large raw datasets are excluded from this repository due to GitHub's file size limits.)*
