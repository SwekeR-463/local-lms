import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np
f = ns["classification_report"]
def ref(y_true, y_pred, scores, C, k=3):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred); n = len(y_true)
    cm = np.zeros((C, C), int); np.add.at(cm, (y_true, y_pred), 1)
    support, tp, pc = cm.sum(1), np.diag(cm), cm.sum(0)
    rec = np.where(support > 0, tp / np.maximum(support, 1), np.nan)
    prec = np.where(pc > 0, tp / np.maximum(pc, 1), 0.0)
    f1 = [0.0 if (prec[c] + rec[c]) == 0 else 2 * prec[c] * rec[c] / (prec[c] + rec[c]) for c in range(C) if support[c] > 0]
    top = np.argsort(-np.asarray(scores), axis=1, kind="stable")[:, :k]
    return dict(confusion=cm, accuracy=tp.sum() / n, per_class_recall=list(rec), macro_f1=float(np.mean(f1)),
                topk_accuracy=float(np.mean([y_true[i] in top[i] for i in range(n)])))
rng = np.random.default_rng(13)
cases = []
yt = rng.integers(0, 5, 200); sc = rng.normal(size=(200, 5)) + np.eye(5)[yt] * 1.5; cases.append((yt, sc.argmax(1), sc, 5, 3))
yt = rng.integers(0, 4, 60); sc = np.round(rng.normal(size=(60, 6)), 0); cases.append((yt, rng.integers(0, 6, 60), sc, 6, 2))  # classes 4,5 absent from y_true, ties in scores
yt = np.array([0, 0, 1, 1]); cases.append((yt, np.array([0, 1, 1, 1]), np.array([[.9, .1], [.4, .6], [.2, .8], [.1, .9]]), 2, 1))
for yt, yp, sc, C, k in cases:
    got, want = f(yt, yp, sc, C, k=k), ref(yt, yp, sc, C, k)
    assert np.array_equal(np.asarray(got["confusion"]), want["confusion"]), "confusion"
    assert abs(got["accuracy"] - want["accuracy"]) < 1e-12, "accuracy"
    assert np.allclose(np.asarray(got["per_class_recall"], float), np.asarray(want["per_class_recall"], float), equal_nan=True), "recall"
    assert abs(got["macro_f1"] - want["macro_f1"]) < 1e-12, "macro_f1"
    assert abs(got["topk_accuracy"] - want["topk_accuracy"]) < 1e-12, "topk"
print("ok")
