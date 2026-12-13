# ml_utils.py - Malligai Fibernet ML helper functions (written by the previous developer)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABELS = {"yes": 1, "no": 0}


def encode_labels(values):
    return [
        LABELS[v.strip().lower()]
        for v in values
    ]



def split_and_scale(X, y, test_size=0.25, seed=42):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y
    )

    scaler = StandardScaler().fit(X_train)

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler
    )


def apply_threshold(probabilities, threshold=0.5):
    return [
        1 if p >= threshold else 0
        for p in probabilities
    ]



def confusion_counts(y_true, y_pred):

    tp = sum(
        a == 1 and p == 1
        for a, p in zip(y_true, y_pred)
    )

    tn = sum(
        a == 0 and p == 0
        for a, p in zip(y_true, y_pred)
    )

    fp = sum(
        a == 0 and p == 1
        for a, p in zip(y_true, y_pred)
    )

    fn = sum(
        a == 1 and p == 0
        for a, p in zip(y_true, y_pred)
    )

    return tp, tn, fp, fn



def precision_recall(y_true, y_pred):
    """precision = TP / (TP + FP), recall = TP / (TP + FN). Use 0.0 when the bottom is 0."""
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return round(precision, 3), round(recall, 3)


def f1(precision, recall):
    """F1 = the harmonic mean of precision and recall. 0.0 when both are 0."""
    if precision + recall == 0:
        return 0.0
    return round((precision + recall) / 2, 3)
