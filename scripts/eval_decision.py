"""Phase 4: decision layer — comparisons C1 (B0 vs B1) and C3 (B0 → B1 → M1 → M2 → M3).

Protocol: fit on train · choose the operating threshold on val (max macro-F1 with false-reject ≤ budget)
· report once on test. Real holdout: evaluated only on rows the student has labelled.
Outputs: results/decision.json, results/decision_test_predictions.csv, reports/figures/decision_*.png
Usage: python scripts/eval_decision.py [--quick] [--frr-budget 0.05]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from shelfready.config import PROJECT_ROOT as ROOT
from shelfready.config import manifest
from shelfready.config import list_profiles, load_config, load_profile, set_seed
from shelfready.decide.calibrate import choose_threshold, decision_metrics, flags, operating_curve
from shelfready.decide.models import PerDefectModel, gbm_factory, logreg_factory
from shelfready.decide.rules import RULES_B0, RULES_B1, RuleSet
from shelfready.decide.verdict import CODES, VERDICTS, verdict
from shelfready.measure.pipeline import feature_sets
from shelfready.versions import run_metadata

FEATURE_PREFIXES = ("sharp", "noise", "exp", "con", "cast", "bg", "frame", "res", "text", "border", "seg")
CUTOFF_EDGE = 0.002  # predicted cut-off: the product mask covers > 0.2% of the image's edge pixels


def load_embeddings(df: pd.DataFrame, quick: bool) -> np.ndarray:
    """Cached ResNet-18 embeddings aligned with df.image_id."""
    from shelfready.decide.embeddings import embed_images
    path = ROOT / "data" / "features" / f"embeddings{'_quick' if quick else ''}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        cache = dict(zip(z["ids"], z["emb"]))
        if all(i in cache for i in df["image_id"]):
            return np.stack([cache[i] for i in df["image_id"]])
    t = time.perf_counter()
    emb = embed_images([ROOT / p for p in df["image_path"]])
    print(f"embedded {len(df)} images in {time.perf_counter() - t:.0f}s")
    np.savez(path, ids=df["image_id"].to_numpy(), emb=emb)
    return emb


def true_verdicts(df: pd.DataFrame, profile: dict) -> list[str]:
    return [verdict({c: r[c] for c in CODES}, profile, bool(r["cutoff"])) for _, r in df.iterrows()]


def predicted_verdicts(flag: pd.DataFrame, sev: pd.DataFrame, cutoff: np.ndarray, profile: dict) -> list[str]:
    out = []
    for i, idx in enumerate(flag.index):
        s = {c: int(sev.at[idx, c]) if flag.at[idx, c] else 0 for c in CODES}
        out.append(verdict(s, profile, bool(cutoff[i])))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--frr-budget", type=float, default=0.05)
    args = ap.parse_args(argv)
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    tag = "_quick" if args.quick else ""
    feats = pd.read_parquet(ROOT / "data" / "features" / f"features{tag}.parquet")
    synth_man = pd.read_csv(manifest("synthetic", args.quick))[["image_id", "cutoff"]]
    feats = feats.merge(synth_man, on="image_id", how="left")
    feats["cutoff"] = feats["cutoff"].fillna(False).astype(bool)
    fcols = [c for c in feats.columns if c.split("_")[0] in FEATURE_PREFIXES and not c.startswith("ms_")]
    sets = feature_sets(fcols)
    seg_cols = [c for c in fcols if c.startswith("seg_")]

    syn = feats[feats["source"] == "synthetic"].reset_index(drop=True)
    parts = {s: syn[syn["split"] == s] for s in ("train", "val", "test")}
    hold = feats[(feats["source"] == "real_holdout") & (feats[CODES].min(axis=1) >= 0)].copy()  # labelled rows only
    if len(hold):
        hold["n_defects"] = (hold[CODES] > 0).sum(axis=1)
    Y = {k: v[CODES].astype(int) for k, v in parts.items()}

    emb_all = load_embeddings(pd.concat([syn, hold]), args.quick)
    emb = {"syn": emb_all[:len(syn)], "hold": emb_all[len(syn):]}
    pca = PCA(32, random_state=seed).fit(emb["syn"][parts["train"].index])

    def X(name: str, d: pd.DataFrame, e: np.ndarray | None = None) -> pd.DataFrame:
        if name == "global":
            return d[sets["global"]]
        if name == "aware":
            return d[sets["product_aware"] + seg_cols]
        if name == "all":
            return d[fcols]
        if name == "emb":
            return pd.DataFrame(e, index=d.index, columns=[f"emb_{i}" for i in range(e.shape[1])])
        if name == "fusion":
            p = pd.DataFrame(pca.transform(e), index=d.index, columns=[f"pca_{i}" for i in range(32)])
            return pd.concat([d[fcols], p], axis=1)
        raise ValueError(name)

    def emb_of(part: str) -> np.ndarray:
        return emb["syn"][parts[part].index]

    methods = {
        "B0 rules, global": ("rules", RULES_B0, None),
        "B1 rules, product-aware": ("rules", RULES_B1, None),
        "M1 GBM, DIP features": ("gbm", None, "all"),
        "M1g GBM, global features only": ("gbm", None, "global"),
        "M1a GBM, product-aware only": ("gbm", None, "aware"),
        "M2 CNN embeddings + LR": ("lr", None, "emb"),
        "M3 fusion GBM (DIP + CNN)": ("gbm", None, "fusion"),
    }
    results, curves, test_pred, importances, fitted = {}, {}, {}, None, {}
    profiles = {n: load_profile(n) for n in list_profiles()}
    true_v = {n: true_verdicts(parts["test"], p) for n, p in profiles.items()}
    cut_pred = (parts["test"]["frame_edge_product"] > CUTOFF_EDGE).to_numpy()

    for name, (kind, spec, xs) in methods.items():
        if kind == "rules":
            model = RuleSet(spec).fit(parts["train"])
            sc = {p: model.predict_scores(parts[p]) for p in ("val", "test")}
            t0 = time.perf_counter(); model.predict_scores(parts["test"]); ms_model = (time.perf_counter() - t0) * 1e3
            sev_test = model.predict_severity(parts["test"])
        else:
            def xx(p):
                return X(xs, parts[p], emb_of(p) if xs in ("emb", "fusion") else None)
            factory = gbm_factory(seed) if kind == "gbm" else logreg_factory(seed)
            model = PerDefectModel(factory).fit(xx("train"), Y["train"], xx("val"), Y["val"])
            sc = {p: model.predict_scores(xx(p)) for p in ("val", "test")}
            t0 = time.perf_counter(); model.predict_scores(xx("test")); ms_model = (time.perf_counter() - t0) * 1e3
            sev_test = model.predict_severity(xx("test"))
            if name.startswith("M1 "):
                importances = model.importances(list(xx("train").columns))
        clean_val = (parts["val"]["n_defects"] == 0).to_numpy()
        curve = operating_curve(sc["val"], Y["val"] > 0, clean_val)
        t = choose_threshold(curve, args.frr_budget)
        clean_test = (parts["test"]["n_defects"] == 0).to_numpy()
        fl = flags(sc["test"], t)
        m = decision_metrics(fl, Y["test"] > 0, clean_test)
        # Threshold-free ranking quality: mean per-defect ROC-AUC (fair to badly calibrated models)
        m["macro_auc"] = float(np.mean([roc_auc_score(Y["test"][c] > 0, sc["test"][c]) for c in CODES
                                        if 0 < (Y["test"][c] > 0).sum() < len(Y["test"])]))
        val_f1 = float(curve.loc[curve["t"] == t, "macro_f1"].iloc[0])
        fitted[name] = (model, t, val_f1, kind, xs)
        # Severity accuracy on correctly detected defects
        tp = fl & (Y["test"] > 0)
        sev_acc = float((sev_test[tp] == Y["test"][tp]).sum().sum() / max(tp.sum().sum(), 1))
        vres = {}
        for pn, prof in profiles.items():
            pv = predicted_verdicts(fl, sev_test, cut_pred, prof)
            tv = true_v[pn]
            conf = pd.crosstab(pd.Series(tv, name="true"), pd.Series(pv, name="pred")).reindex(
                index=VERDICTS, columns=VERDICTS, fill_value=0)
            vres[pn] = {"accuracy": float(np.mean(np.array(pv) == np.array(tv))),
                        "confusion_true_rows_pred_cols": conf.to_dict(orient="index")}
        # ms/image: feature extraction (parallel-worker timing) + model inference (measured here, per image)
        seg_ms = 0.0 if name.startswith(("B0", "M1g")) else float(parts["test"]["ms_segment"].mean())
        res = {"threshold": t, "val_macro_f1_at_threshold": val_f1, **m, "severity_accuracy_on_detected": sev_acc, "verdicts": vres,
               "ms_per_image": {"segment": seg_ms, "measure": float(parts["test"]["ms_measure"].mean()),
                                "model": ms_model / len(parts["test"])}}
        if len(hold) and kind != "rules" and xs in ("emb", "fusion"):
            hs = model.predict_scores(X(xs, hold, emb["hold"]))
        elif len(hold) and kind != "rules":
            hs = model.predict_scores(X(xs, hold))
        elif len(hold):
            hs = model.predict_scores(hold)
        if len(hold):
            res["real_holdout"] = decision_metrics(flags(hs, t), hold[CODES] > 0, (hold["n_defects"] == 0).to_numpy())
            res["real_holdout"]["n"] = int(len(hold))
        results[name] = res
        curves[name] = curve.assign(chosen=curve["t"] == t)
        test_pred[name] = fl.add_prefix(f"{name.split()[0]}_")
        print(f"{name:34s} t={t:.3f}  macroF1={m['macro_f1']:.3f}  recall={m['defect_recall']:.3f}  "
              f"FRR={m['false_reject_rate']:.3f}")

    # Deployment model: best VAL macro-F1 among the main methods (test is not used to choose)
    candidates = [n for n in fitted if n.split()[0] in ("B0", "B1", "M1", "M2", "M3")]
    deploy = max(candidates, key=lambda n: fitted[n][2])
    model, t_dep, _, kind_dep, xs_dep = fitted[deploy]
    clean_train = parts["train"][parts["train"]["n_defects"] == 0]
    import joblib
    bundle = {"method": deploy, "kind": kind_dep, "feature_set": xs_dep, "model": model, "threshold": t_dep,
              "columns": list(X(xs_dep, parts["train"], emb_of("train") if xs_dep in ("emb", "fusion") else None).columns)
              if kind_dep != "rules" else None,
              "pca": pca if xs_dep == "fusion" else None, "cutoff_edge": CUTOFF_EDGE,
              # Clean-catalogue targets used by the fixes (medians of clean TRAIN images)
              "targets": {k: float(clean_train[k].median()) for k in
                          ("exp_p95_product", "exp_p5_product", "con_p5_95_product", "sharp_lapvar_edge",
                           "exp_meanL_product")},
              "clean_quantiles": {k: [float(clean_train[k].quantile(q)) for q in (0.01, 0.5, 0.99)] for k in fcols}}
    if hasattr(model, "factory"):
        model.factory = None  # the trained models do not need their (unpicklable, local) factory
    bundle_path = ROOT / "data" / "models" / "inspector.joblib"
    if not args.quick or not bundle_path.exists():  # quick run on a fresh clone still needs a model to inspect with
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, bundle_path)
    print("deployment model (best val macro-F1):", deploy)

    res_dir = ROOT / "results" / ("quick" if args.quick else "")
    fig_dir = ROOT / cfg["paths"]["figures"] / ("quick" if args.quick else "")
    res_dir.mkdir(parents=True, exist_ok=True)
    out = {"meta": run_metadata(seed),
           "protocol": f"fit on train; threshold on val (max macro-F1, false-reject ≤ {args.frr_budget}); report on test. "
                       "Defect recall = defective images with ≥1 flag; false reject = clean images with ≥1 flag. "
                       "Feature ms measured inside 6 parallel workers (upper bound); model ms measured here.",
           "n": {k: int(len(v)) for k, v in parts.items()} | {"real_holdout_labelled": int(len(hold))},
           "real_holdout_status": "evaluated" if len(hold) else "not run yet — no holdout images labelled",
           "deployment_model": {"method": deploy, "chosen_by": "highest validation macro-F1 at its operating point",
                                "threshold": t_dep},
           "methods": results,
           "m1_top_features_gain": {k: float(v) for k, v in (importances.head(25).items() if importances is not None else [])}}
    (res_dir / "decision.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.concat([parts["test"][["image_id", "defects"]], *test_pred.values()], axis=1).to_csv(
        res_dir / "decision_test_predictions.csv", index=False)
    pd.concat({k: v for k, v in curves.items()}, names=["method"]).to_csv(res_dir / "decision_val_curves.csv")

    from shelfready.report.figures import decision_figures
    decision_figures(results, curves, importances, true_v["strict_white_bg"], fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
