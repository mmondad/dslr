Part 3 (logistic regression) katrunih b had tartib, men root dyal project:

### 1. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 2. Train model

```bash
python3 logreg_train.py datasets/dataset_train.csv
```

Had command katsta3mel:

- `preprocessing.py`
- `logistic_regression.py`
- `matiere-model.txt`
- `learning_rate = 0.1`
- `iterations = 3000`

O katgenerate:

```text
weights.json
```

### 3. Train with cross-validation

Hadi kat3tik accuracy aktar thi9a:

```bash
python3 logreg_train.py datasets/dataset_train.csv --validation-folds 5
```

Output ghadi ykoun b7al:

```text
Validation fold 1: ...%
Validation fold 2: ...%
Mean validation accuracy: ...%
Training accuracy: ...%
```

### 4. Generate test predictions

```bash
python3 logreg_predict.py datasets/dataset_test.csv weights.json
```

Katgenerate:

```text
houses.csv
```

### 5. Check predictions

```bash
head houses.csv
```

### Run everything sequentially

```bash
python3 logreg_train.py datasets/dataset_train.csv --validation-folds 5
python3 logreg_predict.py datasets/dataset_test.csv weights.json
head houses.csv
```

`preprocessing.py` and `logistic_regression.py` makaytrunawch directly; homa modules kayimportihom `logreg_train.py` o `logreg_predict.py`.