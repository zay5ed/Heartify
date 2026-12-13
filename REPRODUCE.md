# Heartify — Reproducing the Experiments

## 1. Environment

Activate the Heartify Conda environment and install the dependencies listed in requirements.txt.

The original development environment uses Python 3.12 on an Apple Silicon MacBook Air.

The complete package snapshot is available in requirements-lock.txt.

## 2. Clinical Models

Download the clinical dataset and run preprocessing:

```bash
python -u src/data_download.py
python -u src/preprocessing.py
```

Train the three clinical models:

```bash
python -u src/train_logistic.py
python -u src/train_random_forest.py
python -u src/train_xgboost.py
```

Compare and test the models:

```bash
python -u src/compare_models.py
python -u src/predict.py
```

## 3. ECG Dataset

Download the ECG Images Dataset of Cardiac Patients:

https://data.mendeley.com/datasets/gwbz3fsgp8/2

Extract the dataset into:

```text
data/ecg/raw/gwbz3fsgp8-2/
```

Run dataset auditing and preparation:

```bash
python -u src/audit_ecg.py
python -u src/audit_near_duplicates.py
python -u src/verify_near_duplicates.py
python -u src/prepare_ecg.py
python -u src/test_ecg_dataset.py
```

## 4. ECG Model Training

```bash
python -u src/train_ecg.py
python -u src/evaluate_ecg.py
```

## 5. Reliability Evaluation

Run validation experiments and select reliability thresholds:

```bash
python -u src/test_ecg_reliability.py
python -u src/evaluate_reliability.py
python -u src/compare_reliability.py
```

Evaluate the independent test set using the frozen thresholds:

```bash
python -u src/evaluate_reliability.py --split test
python -u src/evaluate_final_test.py
```

Do not use independent test results to tune model parameters or reliability thresholds.

## 6. Unified Backend Testing

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u src/test_backend.py
```

## 7. Application

```bash
chmod +x run.sh
./run.sh
```

Navigate to http://localhost:8501.

## Reproducibility Notes

Exact numerical results may vary across hardware, library versions and training runs.

The repository excludes raw datasets and trained model weights. The original datasets must be obtained before running the training scripts.

Patient-level independence and clinical validity have not been established.