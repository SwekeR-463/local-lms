import numpy as np
def classification_report(y_true, y_pred, scores, num_classes, k=3):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n, C = len(y_true), num_classes
    cm = np.zeros((C, C), int)
    np.add.at(cm, (y_true, y_pred), 1)
    support, tp, predicted = cm.sum(1), np.diag(cm), cm.sum(0)
    recall = np.where(support > 0, tp / np.maximum(support, 1), np.nan)
    precision = np.where(predicted > 0, tp / np.maximum(predicted, 1), 0.0)
    f1 = [0.0 if precision[c] + recall[c] == 0 else 2 * precision[c] * recall[c] / (precision[c] + recall[c])
          for c in range(C) if support[c] > 0]
    top = np.argsort(-np.asarray(scores), axis=1, kind="stable")[:, :k]
    return {"confusion": cm, "accuracy": float(tp.sum() / n), "per_class_recall": [float(x) for x in recall],
            "macro_f1": float(np.mean(f1)), "topk_accuracy": float(np.mean([y_true[i] in top[i] for i in range(n)]))}
