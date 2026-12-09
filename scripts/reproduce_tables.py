"""Reproduce Tables 1 and 2 and the DeLong comparison of the paper from the released
out-of-fold predictions (results/predictions/oof_frame_predictions.csv.gz).

Usage:  python scripts/reproduce_tables.py
Outputs are written to results/tables/ and printed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / 'results' / 'predictions' / 'oof_frame_predictions.csv.gz'
OUT = ROOT / 'results' / 'tables'
METRICS = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1', 'auc']
N_BOOT = 2000


def binary_metrics(y, p, thr=0.5):
    """Metrics for the positive class (CA = 1); no class averaging."""
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else np.nan
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return dict(accuracy=(tp + tn) / len(y), sensitivity=sens, specificity=spec,
                precision=prec, f1=f1, auc=auc, tp=tp, fn=fn, fp=fp, tn=tn)


def bootstrap_ci(d, n_boot=N_BOOT, seed=0):
    """Stratified bootstrap over patients."""
    rng = np.random.default_rng(seed)
    pats = d.set_index('patient_id')
    pos = pats.index[pats.label == 1].values
    neg = pats.index[pats.label == 0].values
    samples = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        dd = pats.loc[idx]
        samples.append(binary_metrics(dd.label, dd.prob))
    s = pd.DataFrame(samples)
    point = binary_metrics(d.label, d.prob)
    return {m: (point[m], np.nanpercentile(s[m], 2.5), np.nanpercentile(s[m], 97.5)) for m in METRICS}, point


def _midrank(x):
    order = np.argsort(x); xs = x[order]; n = len(x)
    t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n); out[order] = t
    return out


def delong_test(y, p1, p2):
    """DeLong test for two correlated AUCs (fast algorithm of Sun & Xu, 2014)."""
    y = np.asarray(y).astype(int)
    preds = np.vstack([p1, p2])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    aucs, v01, v10 = [], [], []
    for r in range(2):
        tx, ty, tz = _midrank(pos[r]), _midrank(neg[r]), _midrank(np.concatenate([pos[r], neg[r]]))
        aucs.append(tz[:m].sum() / m / n - (m + 1) / 2 / n)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], 2 * stats.norm.sf(abs(z))


def main():
    preds = pd.read_csv(PRED)
    # video (patient) probability = mean of its frame probabilities
    vid = preds.groupby(['model', 'seed', 'fold', 'patient_id'], as_index=False).agg(
        label=('label', 'first'), prob=('prob', 'mean'))

    # Table 1: mean ± SD over the 15 runs (5 folds x 3 seeds)
    runs = pd.DataFrame([dict(level=lvl, model=m, seed=s, fold=k, **binary_metrics(d.label, d.prob))
                         for lvl, data in [('frame', preds), ('video', vid)]
                         for (m, s, k), d in data.groupby(['model', 'seed', 'fold'])])
    runs.to_csv(OUT / 'metrics_per_run.csv', index=False)
    agg = runs.groupby(['level', 'model'])[METRICS].agg(['mean', 'std'])
    t1 = pd.DataFrame({m: [f'{a:.3f} ± {b:.3f}' for a, b in zip(agg[(m, 'mean')], agg[(m, 'std')])]
                       for m in METRICS}, index=agg.index)
    t1.to_csv(OUT / 'table1_mean_sd.csv')
    print('Table 1 (mean ± SD over runs)\n', t1.loc['video'].to_string(), '\n')

    # Table 2: pooled out-of-fold predictions (mean over seeds), 95% CI by patient bootstrap
    oof = vid.groupby(['model', 'patient_id'], as_index=False).agg(label=('label', 'first'), prob=('prob', 'mean'))
    rows = []
    for m, d in oof.groupby('model'):
        ci, pt = bootstrap_ci(d)
        rows.append({'model': m, **{k: f'{v[0]:.3f} [{v[1]:.3f}-{v[2]:.3f}]' for k, v in ci.items()},
                     'TP': pt['tp'], 'FN': pt['fn'], 'FP': pt['fp'], 'TN': pt['tn']})
    t2 = pd.DataFrame(rows).set_index('model')
    t2.to_csv(OUT / 'table2_video_pooled_ci95.csv')
    print('Table 2 (pooled video-level, 95% CI)\n', t2.to_string(), '\n')

    # DeLong vs. best model, Holm correction
    wide = oof.pivot_table(index=['patient_id', 'label'], columns='model', values='prob').reset_index()
    aucs = {m: roc_auc_score(wide.label, wide[m]) for m in oof.model.unique()}
    best = max(aucs, key=aucs.get)
    dl = []
    for m in aucs:
        if m != best:
            a1, a2, p = delong_test(wide.label.values, wide[best].values, wide[m].values)
            dl.append(dict(reference=best, model=m, auc_reference=a1, auc_model=a2, p=p))
    dl = pd.DataFrame(dl).sort_values('p').reset_index(drop=True)
    k = len(dl)
    dl['p_holm'] = np.minimum(1, np.maximum.accumulate(dl.p.values * (k - np.arange(k))))
    dl.to_csv(OUT / 'delong_vs_best.csv', index=False)
    print('DeLong vs. best (Holm)\n', dl.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
