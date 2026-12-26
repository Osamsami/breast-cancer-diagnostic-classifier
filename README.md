# WDBC classification exercise

This is an educational KNN experiment on 569 rows of the [Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). Use it only to study model evaluation.

## Correction

The historical notebook chose k using test errors. Scaling also preceded its fold split. Its 170 correct predictions on 171 test rows and 96.47% cross-validation figure are unsuitable as independent estimates. The notebook remains for inspection. Use train.py for the corrected analysis.

## Reproduce

Use a virtual environment. From the project root run

```sh
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

The script drops identifiers and the empty column. Five stratified outer folds (seed 70) estimate performance. Within each outer training fold, five stratified inner folds (seed 71) compare k from 1 to 20 by accuracy. Each fit learns its own StandardScaler. Ties favor the smallest k.

## Pooled out-of-fold results

| Actual class | Predicted benign | Predicted malignant |
|---|---:|---:|
| Benign | 352 | 5 |
| Malignant | 17 | 195 |

547 of 569 correct (96.13%). With malignant as the positive class, precision was 97.50%, recall 91.98% and F1 94.66%. Selected k values were 3, 8, 5, 9 and 5. The observations come from one dataset that has been explored before. External validation is absent.

Running train.py also selects a separate full-data demo model (k = 3 locally) under models/nested/. The UI uses that local refit. Its vote fractions are uncalibrated. The older top-level model files remain historical. The UI, pinned environment and container still need verification.
