# Wearable-sensor Freezing of Gait (FoG) detection in Parkinson's disease

Internship project (work in progress). Goal: detect freezing of gait from wearable IMU
sensors with lightweight, CPU-friendly machine learning, and test it on patients the model
has never seen.

## Dataset
[FoG-STAR](https://zenodo.org/records/17838806) (Borzì et al., CC BY 4.0): 22 people with
Parkinson's disease, 4 IMUs (both ankles, back, wrist), 60 Hz, 329,027 samples, 101 expert-labelled
FoG episodes. The data is not included here; the script downloads it.

Note: the `fog_severity` column is the **type** of freeze (1 shuffling, 2 trembling, 3 akinesia),
not a mild-to-severe score.

## What the pipeline does (`fog_pipeline.py`)
1. Causal low-pass filter, 2 s windows with a 0.5 s step
2. Time- and frequency-domain features (spread, jerk, locomotor/freeze band power, freeze index, spectral entropy) for every axis and each sensor's magnitude
3. Models: Logistic Regression, Random Forest, Gradient Boosting, plus a one-feature freeze-index baseline
4. **Leave-one-subject-out** validation, so each patient is tested with a model trained on the others; decision thresholds are tuned on training patients only
5. Outputs: detection, freeze-type classification, share of time frozen per patient, early prediction (2 s before onset), sensor comparison and CPU cost

## Run
```
pip install -r requirements.txt
python fog_pipeline.py
python plot_freeze.py ankleR_acc_x
```
It takes about an hour on a free Google Colab CPU.

## Results so far (run 1)
Full numbers are in `results/summary_run1.txt` (typed from screenshots of the run output).

| Task | Best result | Chance / baseline |
|---|---|---|
| FoG detection (Gradient Boosting) | sensitivity 0.81, specificity 0.87, AUPRC 0.73 | AUPRC chance 0.20; freeze-index baseline 0.45 |
| Freeze type (Random Forest, on true FoG windows) | balanced accuracy 0.48 | 0.33 |
| Share of time frozen per patient | Spearman 0.89 | |
| Early prediction, 2 s ahead (Gradient Boosting) | AUPRC 0.13 | chance 0.05 |
| Sensors (Random Forest, detection AUPRC) | all four 0.72, right ankle alone 0.70, left ankle 0.44 | |

## Limitations
- False alarms are high (about 140-170 per hour), so this is not usable as a device yet.
- Freeze-type classification is weak, especially for shuffling.
- Early prediction is only slightly better than chance.
- The left/right ankle difference is unexplained and needs checking.
- The "best model" was picked using the same test folds, so scores are slightly optimistic.
- Results come from one run and one random seed.

## Next steps
- Reduce false alarms (smooth decisions over several seconds)
- Try XGBoost and feature selection
- Investigate the left/right ankle gap
- Report patient-level results, not only pooled ones

## Credits
Developed with AI assistance (Claude). Dataset: Borzì, L. et al., FoG-STAR, Zenodo,
doi:10.5281/zenodo.17838806 and *Scientific Data* 13, 305 (2026), doi:10.1038/s41597-026-06645-1.
