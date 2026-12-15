"""Freezing of Gait (FoG) detection, type classification and early prediction on FoG-STAR.

Run:  python fog_pipeline.py            (downloads the data into ./data if missing)
Data: https://zenodo.org/records/17838806  (CC BY 4.0, cite the authors)

Every score comes from leave-one-subject-out testing: the person being tested is
never in the training data. Filtering and features use only past samples.
"""
import argparse
import pickle
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://zenodo.org/records/17838806/files/{}?download=1"
FS = 60                 # Hz
WIN = 2 * FS            # 2 s window
STEP = FS // 2          # new decision every 0.5 s
PRE = 2 * FS            # "pre-FoG" = the 2 s before an episode starts
SENSORS = ["ankleL", "ankleR", "back", "wrist"]
SEED = 42
LINES = []


def log(text=""):
    print(text, flush=True)
    LINES.append(str(text))


# ---------------------------------------------------------------- data
def load(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "sensor_data.csv"
    if not path.exists():
        log("Downloading sensor_data.csv (about 120 MB)...")
        urllib.request.urlretrieve(URL.format(path.name), path)
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]
    channels = [f"{s}_{k}_{a}" for s in SENSORS for k in ("acc", "gyro") for a in "xyz"]
    needed = channels + ["timestamp", "fog", "fog_severity", "subjectID", "sessionID", "taskID"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}\nColumns in file: {list(df.columns)}")
    df["fog"] = df["fog"].fillna(0).astype(int)
    df["fog_severity"] = df["fog_severity"].fillna(0).astype(int)
    return df, channels


def segments(df):
    """Continuous recordings: split on subject/session/task change or a time gap."""
    keys = df[["subjectID", "sessionID", "taskID"]]
    dt = df["timestamp"].diff()
    new = (keys != keys.shift()).any(axis=1) | (dt <= 0) | (dt > 1000)
    for _, seg in df.groupby(new.cumsum(), sort=False):
        yield seg


def onsets_offsets(fog):
    d = np.diff(np.r_[0, fog, 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]     # offsets are exclusive


# ---------------------------------------------------------------- features
def feature_names(channels):
    signals = channels + [f"{s}_{k}_mag" for s in SENSORS for k in ("acc", "gyro")]
    stats = ["mean", "std", "rms", "range", "jerk", "p_loco", "p_freeze",
             "freeze_index", "p_total", "dom_freq", "entropy"]
    return [f"{c}__{s}" for c in signals for s in stats]


def window_features(w):
    """w: (samples, signals) -> 1-D vector, grouped by signal."""
    spec = np.abs(np.fft.rfft((w - w.mean(0)) * np.hanning(len(w))[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(len(w), 1 / FS)
    loco = spec[(f >= 0.5) & (f < 3)].sum(0)
    freeze = spec[(f >= 3) & (f <= 8)].sum(0)
    total = spec[1:].sum(0)
    p = spec[1:] / (total + 1e-12)
    feats = np.stack([
        w.mean(0), w.std(0), np.sqrt((w ** 2).mean(0)), np.ptp(w, axis=0),
        np.diff(w, axis=0).std(0),
        np.log1p(loco), np.log1p(freeze), np.log((freeze + 1e-6) / (loco + 1e-6)),
        np.log1p(total), f[1:][spec[1:].argmax(0)],
        -(p * np.log(p + 1e-12)).sum(0) / np.log(len(p)),
    ])
    return feats.T.ravel()


def build_windows(df, channels):
    sos = butter(4, 20, btype="low", fs=FS, output="sos")
    X, rows, episodes = [], [], []
    for seg_id, seg in enumerate(segments(df)):
        raw = seg[channels].interpolate().bfill().fillna(0).to_numpy(float)
        zi = sosfilt_zi(sos)[:, :, None] * raw[0]
        sig, _ = sosfilt(sos, raw, axis=0, zi=zi)          # causal filter
        mags = [np.linalg.norm(sig[:, i:i + 3], axis=1) for i in range(0, sig.shape[1], 3)]
        sig = np.column_stack([sig] + mags)

        fog, sev = seg["fog"].to_numpy(), seg["fog_severity"].to_numpy()
        on, off = onsets_offsets(fog)
        subject = seg["subjectID"].iloc[0]
        episodes += [(seg_id, subject, a, b) for a, b in zip(on, off)]

        for start in range(0, len(seg) - WIN + 1, STEP):
            end = start + WIN
            inside = sev[start:end][(fog[start:end] == 1) & (sev[start:end] > 0)]
            y = int(fog[start:end].mean() >= 0.5)
            # early prediction: only windows that contain no freezing at all
            pre = -1
            if not fog[start:end].any():
                if any(0 <= a - end < PRE for a in on):
                    pre = 1
                elif not any(0 <= start - b < PRE for b in off):
                    pre = 0
            X.append(window_features(sig[start:end]))
            rows.append((subject, seg_id, start, end, y,
                         int(np.bincount(inside).argmax()) if y and len(inside) else 0, pre))
    meta = pd.DataFrame(rows, columns=["subject", "segment", "start", "end", "fog", "type", "pre"])
    ep = pd.DataFrame(episodes, columns=["segment", "subject", "onset", "offset"])
    return np.nan_to_num(np.array(X, dtype=np.float32)), meta, ep


# ---------------------------------------------------------------- models
def models():
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000)),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
        "GradientBoosting": HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced",
            max_bins=63, max_features=0.3,
            early_stopping=False, random_state=SEED),
    }


def best_threshold(model, X, y, groups):
    """Choose the decision threshold using training subjects only."""
    prob = np.zeros(len(y))
    for tr, va in GroupKFold(3).split(X, y, groups):
        prob[va] = model.fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    grid = np.linspace(0.05, 0.95, 19)
    return grid[np.argmax([f1_score(y, prob >= t, zero_division=0) for t in grid])]


def loso_binary(model, X, y, groups, tune=True):
    prob, pred = np.zeros(len(y)), np.zeros(len(y), int)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        t = best_threshold(model, X[tr], y[tr], groups[tr]) if tune else 0.5
        prob[te] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        pred[te] = prob[te] >= t
    return prob, pred


def report_detection(name, meta, ep, prob, pred):
    y = meta.fog.to_numpy()
    tp, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 1)).sum()
    tn, fp = ((pred == 0) & (y == 0)).sum(), ((pred == 1) & (y == 0)).sum()
    per = []
    for s in np.unique(meta.subject):
        m = (meta.subject == s).to_numpy()
        if 0 < y[m].sum() < m.sum():
            per.append((average_precision_score(y[m], prob[m]), f1_score(y[m], pred[m])))
    per = np.array(per)
    found, delays = 0, []
    for e in ep.itertuples():
        hit = meta[(meta.segment == e.segment) & (pred == 1)
                   & (meta.end > e.onset) & (meta.start < e.offset)]
        if len(hit):
            found += 1
            delays.append(max(0, hit.end.min() - e.onset) / FS)
    # false alarm = a new run of positive decisions that touches no real freezing
    false_alarms = 0
    for seg_id, g in meta.assign(p=pred).groupby("segment"):
        run = (g.p != g.p.shift()).cumsum()
        for _, r in g[g.p == 1].groupby(run[g.p == 1]):
            touches = ((ep.segment == seg_id) & (ep.onset < r.end.max())
                       & (ep.offset > r.start.min())).any()
            false_alarms += not touches
    hours = meta.groupby("segment").end.max().sum() / FS / 3600
    log(f"\n{name}")
    log(f"  sensitivity {tp / max(tp + fn, 1):.3f}   specificity {tn / max(tn + fp, 1):.3f}   "
        f"F1 {2 * tp / max(2 * tp + fp + fn, 1):.3f}")
    log(f"  AUROC {roc_auc_score(y, prob):.3f}   AUPRC {average_precision_score(y, prob):.3f} "
        f"(chance = {y.mean():.3f})")
    if len(per):
        log(f"  per subject (n={len(per)} with FoG): AUPRC {per[:, 0].mean():.3f} +/- {per[:, 0].std():.3f}, "
            f"F1 {per[:, 1].mean():.3f} +/- {per[:, 1].std():.3f}")
    delay = f"{np.median(delays):.1f} s" if delays else "n/a"
    log(f"  episodes found {found}/{len(ep)}, median delay {delay}, "
        f"false alarms per hour {false_alarms / hours:.1f}")
    return average_precision_score(y, prob)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df, channels = load(Path(args.data))
    X, meta, ep = build_windows(df, channels)
    names = np.array(feature_names(channels))
    groups = meta.subject.to_numpy()
    log("DATASET (check these against the task sheet: 22 subjects, 329,027 samples, 101 episodes)")
    log(f"  subjects {df.subjectID.nunique()}, samples {len(df):,}, episodes {len(ep)}, "
        f"windows {len(meta):,}, FoG windows {meta.fog.mean():.1%}")

    log("\n=== 1. FoG DETECTION (leave-one-subject-out) ===")
    ankle = np.array([n.startswith("ankle") and "_acc_" in n and n.endswith("freeze_index") for n in names])
    prob, pred = loso_binary(models()["LogisticRegression"], X[:, ankle], meta.fog.to_numpy(), groups)
    report_detection("Baseline: ankle freeze index only", meta, ep, prob, pred)
    scores, outputs = {}, {}
    for name, model in models().items():
        prob, pred = loso_binary(model, X, meta.fog.to_numpy(), groups)
        scores[name] = report_detection(name, meta, ep, prob, pred)
        outputs[name] = (prob, pred)
    best = max(scores, key=scores.get)
    log(f"\nBest by pooled AUPRC: {best} (chosen on test scores, so slightly optimistic)")
    meta.assign(prob=outputs[best][0], pred=outputs[best][1]).to_csv(out / "detection_predictions.csv", index=False)

    log("\n=== 2. FoG TYPE ('fog_severity': 1 shuffling, 2 trembling, 3 akinesia) ===")
    m = meta.type.to_numpy() > 0
    yt, gt, Xt = meta.type.to_numpy()[m], groups[m], X[m]
    table = meta[m].groupby("type").agg(windows=("type", "size"), subjects=("subject", "nunique"))
    log(table.to_string())
    guess, majority = np.zeros_like(yt), np.zeros_like(yt)
    for tr, te in LeaveOneGroupOut().split(Xt, yt, gt):
        majority[te] = np.bincount(yt[tr]).argmax()
        guess[te] = (models()["RandomForest"].fit(Xt[tr], yt[tr]).predict(Xt[te])
                     if len(np.unique(yt[tr])) > 1 else majority[te])
    labels = np.unique(yt)
    log("Scored on true FoG windows only, i.e. assumes detection is already correct.")
    for name, p in (("Always guess the commonest type", majority), ("RandomForest", guess)):
        log(f"  {name}: balanced accuracy {balanced_accuracy_score(yt, p):.3f}, "
            f"macro F1 {f1_score(yt, p, average='macro', labels=labels, zero_division=0):.3f}")
    log("  confusion matrix (rows = true, columns = predicted), types " + str(labels.tolist()))
    log(confusion_matrix(yt, guess, labels=labels))

    log("\n=== 3. FoG BURDEN per person (share of time frozen) ===")
    burden = meta.assign(pred=outputs[best][1]).groupby("subject")[["fog", "pred"]].mean()
    burden.columns = ["true_share", "predicted_share"]
    burden.to_csv(out / "burden_per_subject.csv")
    log(f"  mean absolute error {(burden.true_share - burden.predicted_share).abs().mean():.3f}, "
        f"Spearman correlation {burden.corr(method='spearman').iloc[0, 1]:.3f}")

    log("\n=== 4. EARLY PREDICTION (2 s before onset) ===")
    m = meta.pre.to_numpy() >= 0
    yp, gp = meta.pre.to_numpy()[m], groups[m]
    log(f"  pre-FoG windows {yp.sum()}, normal windows {(yp == 0).sum()}")
    if yp.sum() >= 20:
        for name, model in models().items():
            prob, _ = loso_binary(model, X[m], yp, gp, tune=False)
            log(f"  {name}: AUROC {roc_auc_score(yp, prob):.3f}, "
                f"AUPRC {average_precision_score(yp, prob):.3f} (chance = {yp.mean():.3f})")
    else:
        log("  too few pre-FoG windows to evaluate")

    log("\n=== 5. WHICH SENSORS ARE NEEDED (RandomForest, detection AUPRC) ===")
    sets = {s: [s] for s in SENSORS}
    sets.update({"both ankles": ["ankleL", "ankleR"], "ankle + back": ["ankleL", "back"], "all four": SENSORS})
    for label, keep in sets.items():
        cols = np.array([n.split("_")[0] in keep for n in names])
        prob, _ = loso_binary(models()["RandomForest"], X[:, cols], meta.fog.to_numpy(), groups, tune=False)
        log(f"  {label:14s} {average_precision_score(meta.fog, prob):.3f}")

    log("\n=== 6. COST ON CPU (model only, trained on all subjects) ===")
    for name, model in models().items():
        model.fit(X, meta.fog)
        if name == "RandomForest":
            model.set_params(n_jobs=1)
        t = time.perf_counter()
        for i in range(100):
            model.predict_proba(X[i % len(X):i % len(X) + 1])
        ms = (time.perf_counter() - t) * 10
        log(f"  {name}: {len(pickle.dumps(model)) / 1024:.0f} KB, {ms:.2f} ms per decision")

    (out / "summary.txt").write_text("\n".join(LINES))
    log(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
