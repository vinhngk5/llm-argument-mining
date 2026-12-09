"""Tabular/hybrid scoring models with strict in-fold TF-IDF+SVD and zero demographic leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from aes_am.data.asap import NON_FEATURE_COLS


def assert_no_demographic_leakage(columns: list[str] | pd.Index) -> None:
    """Fail fast if any demographic or metadata column enters a model feature matrix."""
    bad = set(columns) & set(NON_FEATURE_COLS)
    if bad:
        raise AssertionError(f"Leakage guard triggered! Forbidden columns in features: {sorted(bad)}")


@dataclass
class CVModelResult:
    """Out-of-fold and test continuous predictions plus optional fitted fold artifacts."""

    name: str
    oof_raw: np.ndarray
    test_raw: np.ndarray | None
    feature_names: list[str]
    top_importances: list[tuple[str, float]]
    artifacts: list[dict[str, Any]] | None = None
    prompt_categories: list[str] | None = None


def build_fold_tfidf_svd(
    train_texts: pd.Series,
    val_texts: pd.Series,
    test_texts: pd.Series | None,
    max_features: int = 10000,
    svd_components: int = 48,
    min_df: int = 3,
    seed: int = 42,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    list[str],
    TfidfVectorizer,
    TruncatedSVD,
]:
    """Fit TF-IDF + TruncatedSVD strictly inside a single training fold."""
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
    )
    x_tr_tfidf = vec.fit_transform(train_texts.astype(str))
    x_va_tfidf = vec.transform(val_texts.astype(str))
    x_te_tfidf = vec.transform(test_texts.astype(str)) if test_texts is not None else None

    n_comp = min(svd_components, max(1, x_tr_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    tr_svd = svd.fit_transform(x_tr_tfidf)
    va_svd = svd.transform(x_va_tfidf)
    te_svd = svd.transform(x_te_tfidf) if x_te_tfidf is not None else None
    cols = [f"tfidf_svd_{i}" for i in range(n_comp)]
    return tr_svd, va_svd, te_svd, cols, vec, svd


def _encode_prompt_feature(
    train_prompts: pd.Series,
    val_prompts: pd.Series,
    test_prompts: pd.Series | None,
    categories: list[str],
) -> tuple[pd.Series, pd.Series, pd.Series | None]:
    dtype = pd.CategoricalDtype(categories=categories, ordered=False)
    tr_cat = train_prompts.astype(str).astype(dtype)
    va_cat = val_prompts.astype(str).astype(dtype)
    te_cat = test_prompts.astype(str).astype(dtype) if test_prompts is not None else None
    return tr_cat, va_cat, te_cat


def _prepare_fold_frames(
    base_features_train: pd.DataFrame,
    base_features_test: pd.DataFrame | None,
    train_prompts: pd.Series,
    test_prompts: pd.Series | None,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    use_tfidf_svd: bool,
    train_texts: pd.Series | None,
    test_texts: pd.Series | None,
    tfidf_cfg: dict[str, int],
    seed: int,
    use_prompt_feature: bool = True,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame | None,
    TfidfVectorizer | None,
    TruncatedSVD | None,
    list[str],
]:
    assert_no_demographic_leakage(base_features_train.columns)
    all_prompts = sorted(train_prompts.astype(str).unique().tolist())

    x_tr = base_features_train.iloc[tr_idx].reset_index(drop=True).copy()
    x_va = base_features_train.iloc[va_idx].reset_index(drop=True).copy()
    x_te = base_features_test.reset_index(drop=True).copy() if base_features_test is not None else None

    vec: TfidfVectorizer | None = None
    svd: TruncatedSVD | None = None
    if use_tfidf_svd:
        if train_texts is None:
            raise ValueError("train_texts must be provided when use_tfidf_svd=True")
        tr_svd, va_svd, te_svd, svd_cols, vec, svd = build_fold_tfidf_svd(
            train_texts.iloc[tr_idx],
            train_texts.iloc[va_idx],
            test_texts,
            max_features=tfidf_cfg.get("tfidf_max_features", 10000),
            svd_components=tfidf_cfg.get("svd_components", 48),
            min_df=tfidf_cfg.get("tfidf_min_df", 3),
            seed=seed,
        )
        for j, col in enumerate(svd_cols):
            x_tr[col] = tr_svd[:, j]
            x_va[col] = va_svd[:, j]
            if x_te is not None and te_svd is not None:
                x_te[col] = te_svd[:, j]

    if use_prompt_feature:
        tr_p, va_p, te_p = _encode_prompt_feature(
            train_prompts.iloc[tr_idx],
            train_prompts.iloc[va_idx],
            test_prompts,
            all_prompts,
        )
        x_tr["prompt_cat"] = tr_p.reset_index(drop=True)
        x_va["prompt_cat"] = va_p.reset_index(drop=True)
        if x_te is not None and te_p is not None:
            x_te["prompt_cat"] = te_p.reset_index(drop=True)
    return x_tr, x_va, x_te, vec, svd, all_prompts


def run_cv_lgbm_regressor(
    name: str,
    features_train: pd.DataFrame,
    y_train: np.ndarray,
    prompts_train: pd.Series,
    folds: np.ndarray,
    features_test: pd.DataFrame | None = None,
    prompts_test: pd.Series | None = None,
    use_tfidf_svd: bool = False,
    texts_train: pd.Series | None = None,
    texts_test: pd.Series | None = None,
    tfidf_cfg: dict[str, int] | None = None,
    lgbm_cfg: dict[str, Any] | None = None,
    seed: int = 42,
    use_prompt_feature: bool = True,
    return_artifacts: bool = False,
) -> CVModelResult:
    """5-fold CV LightGBM regressor with optional in-fold TF-IDF+SVD and artifact export."""
    t_cfg = tfidf_cfg or {}
    l_cfg = lgbm_cfg or {}
    oof_raw = np.zeros(len(features_train), dtype=float)
    test_preds: list[np.ndarray] = []
    imp_acc: np.ndarray | None = None
    feat_names: list[str] = []
    artifacts: list[dict[str, Any]] = []
    all_prompts_saved: list[str] = []

    unique_folds = sorted(np.unique(folds).tolist())
    for k in unique_folds:
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        x_tr, x_va, x_te, vec, svd, all_prompts_saved = _prepare_fold_frames(
            features_train,
            features_test,
            prompts_train,
            prompts_test,
            tr_idx,
            va_idx,
            use_tfidf_svd,
            texts_train,
            texts_test,
            t_cfg,
            seed + k,
            use_prompt_feature=use_prompt_feature,
        )
        feat_names = list(x_tr.columns)
        model = lgb.LGBMRegressor(
            n_estimators=int(l_cfg.get("n_estimators", 600)),
            learning_rate=float(l_cfg.get("learning_rate", 0.05)),
            num_leaves=int(l_cfg.get("num_leaves", 31)),
            min_child_samples=int(l_cfg.get("min_child_samples", 20)),
            colsample_bytree=float(l_cfg.get("colsample_bytree", 0.8)),
            subsample=float(l_cfg.get("subsample", 0.8)),
            subsample_freq=1,
            random_state=seed + k,
            n_jobs=int(l_cfg.get("n_jobs", -1)),
            verbose=-1,
        )
        model.fit(
            x_tr,
            y_train[tr_idx],
            eval_set=[(x_va, y_train[va_idx])],
            callbacks=[lgb.early_stopping(int(l_cfg.get("early_stopping_rounds", 40)), verbose=False)],
        )
        oof_raw[va_idx] = model.predict(x_va)
        if x_te is not None:
            test_preds.append(np.asarray(model.predict(x_te), dtype=float))
        gain = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
        imp_acc = gain if imp_acc is None else imp_acc + gain
        if return_artifacts:
            artifacts.append(
                {
                    "fold": int(k),
                    "model": model,
                    "tfidf": vec,
                    "svd": svd,
                    "feature_names": feat_names,
                }
            )

    test_raw = np.mean(test_preds, axis=0) if test_preds else None
    top_imps: list[tuple[str, float]] = []
    if imp_acc is not None and feat_names:
        avg_imp = imp_acc / float(len(unique_folds))
        top_imps = sorted(
            [(fn, float(val)) for fn, val in zip(feat_names, avg_imp, strict=True)],
            key=lambda x: x[1],
            reverse=True,
        )[:25]
    return CVModelResult(
        name=name,
        oof_raw=oof_raw,
        test_raw=test_raw,
        feature_names=feat_names,
        top_importances=top_imps,
        artifacts=artifacts if return_artifacts else None,
        prompt_categories=all_prompts_saved if use_prompt_feature else None,
    )


def run_cv_ordinal_lgbm(
    name: str,
    features_train: pd.DataFrame,
    y_train: np.ndarray,
    prompts_train: pd.Series,
    folds: np.ndarray,
    features_test: pd.DataFrame | None = None,
    prompts_test: pd.Series | None = None,
    use_tfidf_svd: bool = False,
    texts_train: pd.Series | None = None,
    texts_test: pd.Series | None = None,
    tfidf_cfg: dict[str, int] | None = None,
    lgbm_cfg: dict[str, Any] | None = None,
    seed: int = 42,
    use_prompt_feature: bool = True,
    return_artifacts: bool = False,
) -> CVModelResult:
    """5-fold CV Cumulative Ordinal LightGBM (5 binary classifiers for y >= 2..6)."""
    t_cfg = tfidf_cfg or {}
    l_cfg = lgbm_cfg or {}
    oof_raw = np.ones(len(features_train), dtype=float)
    test_preds: list[np.ndarray] = []
    feat_names: list[str] = []
    artifacts: list[dict[str, Any]] = []
    all_prompts_saved: list[str] = []

    unique_folds = sorted(np.unique(folds).tolist())
    for k in unique_folds:
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        x_tr, x_va, x_te, vec, svd, all_prompts_saved = _prepare_fold_frames(
            features_train,
            features_test,
            prompts_train,
            prompts_test,
            tr_idx,
            va_idx,
            use_tfidf_svd,
            texts_train,
            texts_test,
            t_cfg,
            seed + k,
            use_prompt_feature=use_prompt_feature,
        )
        feat_names = list(x_tr.columns)
        va_sum = np.zeros(len(va_idx), dtype=float)
        te_sum = np.zeros(len(x_te), dtype=float) if x_te is not None else None
        thr_models: dict[int, Any] = {}

        for thr in (2, 3, 4, 5, 6):
            y_tr_bin = (y_train[tr_idx] >= thr).astype(int)
            y_va_bin = (y_train[va_idx] >= thr).astype(int)
            if len(np.unique(y_tr_bin)) < 2:
                const_p = float(y_tr_bin[0])
                thr_models[thr] = const_p
                va_sum += const_p
                if te_sum is not None:
                    te_sum += const_p
                continue

            clf = lgb.LGBMClassifier(
                n_estimators=int(l_cfg.get("n_estimators", 600)),
                learning_rate=float(l_cfg.get("learning_rate", 0.05)),
                num_leaves=int(l_cfg.get("num_leaves", 31)),
                min_child_samples=int(l_cfg.get("min_child_samples", 20)),
                colsample_bytree=float(l_cfg.get("colsample_bytree", 0.8)),
                subsample=float(l_cfg.get("subsample", 0.8)),
                subsample_freq=1,
                random_state=seed + k * 10 + thr,
                n_jobs=int(l_cfg.get("n_jobs", -1)),
                verbose=-1,
            )
            clf.fit(
                x_tr,
                y_tr_bin,
                eval_set=[(x_va, y_va_bin)],
                callbacks=[
                    lgb.early_stopping(int(l_cfg.get("early_stopping_rounds", 40)), verbose=False)
                ],
            )
            thr_models[thr] = clf
            va_sum += np.asarray(clf.predict_proba(x_va), dtype=float)[:, 1]
            if x_te is not None and te_sum is not None:
                te_sum += np.asarray(clf.predict_proba(x_te), dtype=float)[:, 1]

        oof_raw[va_idx] = 1.0 + va_sum
        if te_sum is not None:
            test_preds.append(1.0 + te_sum)
        if return_artifacts:
            artifacts.append(
                {
                    "fold": int(k),
                    "models": thr_models,
                    "tfidf": vec,
                    "svd": svd,
                    "feature_names": feat_names,
                }
            )

    test_raw = np.mean(test_preds, axis=0) if test_preds else None
    return CVModelResult(
        name=name,
        oof_raw=oof_raw,
        test_raw=test_raw,
        feature_names=feat_names,
        top_importances=[],
        artifacts=artifacts if return_artifacts else None,
        prompt_categories=all_prompts_saved if use_prompt_feature else None,
    )


def run_cv_ridge(
    name: str,
    features_train: pd.DataFrame,
    y_train: np.ndarray,
    prompts_train: pd.Series,
    folds: np.ndarray,
    features_test: pd.DataFrame | None = None,
    prompts_test: pd.Series | None = None,
    use_prompt_feature: bool = True,
    return_artifacts: bool = False,
) -> CVModelResult:
    """5-fold CV Ridge regression with optional one-hot prompt dummies and zero leakage."""
    assert_no_demographic_leakage(features_train.columns)
    all_prompts = sorted(prompts_train.astype(str).unique().tolist())

    def to_matrix(df: pd.DataFrame, prompts: pd.Series | None) -> np.ndarray:
        if not use_prompt_feature:
            return df.to_numpy(dtype=float)
        if prompts is None:
            raise ValueError("prompts must be provided when use_prompt_feature=True")
        p_ohe = pd.get_dummies(prompts.astype(str), dtype=float).reindex(
            columns=all_prompts, fill_value=0.0
        )
        return np.hstack([df.to_numpy(dtype=float), p_ohe.to_numpy(dtype=float)])

    x_all = to_matrix(features_train, prompts_train)
    x_te = to_matrix(features_test, prompts_test) if features_test is not None else None
    oof_raw = np.zeros(len(features_train), dtype=float)
    test_preds: list[np.ndarray] = []
    artifacts: list[dict[str, Any]] = []
    base_cols = list(features_train.columns)

    for k in sorted(np.unique(folds).tolist()):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_all[tr_idx])
        x_va_s = scaler.transform(x_all[va_idx])
        model = RidgeCV(alphas=np.logspace(-2, 4, 25))
        model.fit(x_tr_s, y_train[tr_idx])
        oof_raw[va_idx] = model.predict(x_va_s)
        if x_te is not None:
            test_preds.append(np.asarray(model.predict(scaler.transform(x_te)), dtype=float))
        if return_artifacts:
            artifacts.append(
                {
                    "fold": int(k),
                    "scaler": scaler,
                    "model": model,
                    "base_feature_names": base_cols,
                    "all_prompts": all_prompts,
                }
            )

    test_raw = np.mean(test_preds, axis=0) if test_preds else None
    return CVModelResult(
        name=name,
        oof_raw=oof_raw,
        test_raw=test_raw,
        feature_names=base_cols,
        top_importances=[],
        artifacts=artifacts if return_artifacts else None,
        prompt_categories=all_prompts if use_prompt_feature else None,
    )


def _prepare_serve_frame(
    base_feats_df: pd.DataFrame,
    fold_art: dict[str, Any],
    texts: pd.Series | None,
    prompts: pd.Series | None,
    use_prompt_feature: bool,
    prompt_categories: list[str] | None,
) -> pd.DataFrame:
    """Assemble exact feature frame matching training fold schema for serving."""
    assert_no_demographic_leakage(base_feats_df.columns)
    x = base_feats_df.reset_index(drop=True).copy()
    vec = fold_art.get("tfidf")
    svd = fold_art.get("svd")
    if vec is not None and svd is not None:
        if texts is None:
            raise ValueError("texts required for TF-IDF+SVD bundle prediction")
        svd_arr = svd.transform(vec.transform(texts.astype(str)))
        for j in range(svd_arr.shape[1]):
            x[f"tfidf_svd_{j}"] = svd_arr[:, j]
    if use_prompt_feature:
        if prompts is None or prompt_categories is None:
            raise ValueError("prompts and prompt_categories required when use_prompt_feature=True")
        dtype = pd.CategoricalDtype(categories=prompt_categories, ordered=False)
        x["prompt_cat"] = prompts.astype(str).reset_index(drop=True).astype(dtype)
    expected_cols = list(fold_art["feature_names"])
    return x[expected_cols]


def predict_from_bundle_artifact(
    bundle_obj: dict[str, Any],
    base_feats_df: pd.DataFrame,
    texts: pd.Series | None = None,
    prompts: pd.Series | None = None,
) -> np.ndarray:
    """Run averaged 5-fold prediction from a serialized CV model bundle dictionary."""
    model_kind = str(bundle_obj["model_kind"])
    use_prompt = bool(bundle_obj["use_prompt_feature"])
    prompt_cats = bundle_obj.get("prompt_categories")
    artifacts: list[dict[str, Any]] = bundle_obj["artifacts"]

    preds: list[np.ndarray] = []
    for art in artifacts:
        if model_kind == "lgbm_regressor":
            x = _prepare_serve_frame(base_feats_df, art, texts, prompts, use_prompt, prompt_cats)
            preds.append(np.asarray(art["model"].predict(x), dtype=float))
        elif model_kind == "ordinal_lgbm":
            x = _prepare_serve_frame(base_feats_df, art, texts, prompts, use_prompt, prompt_cats)
            s = np.ones(len(x), dtype=float)
            for thr in (2, 3, 4, 5, 6):
                clf_or_const = art["models"][thr]
                if isinstance(clf_or_const, (int, float)):
                    s += float(clf_or_const)
                else:
                    s += np.asarray(clf_or_const.predict_proba(x), dtype=float)[:, 1]
            preds.append(s)
        elif model_kind == "ridge":
            base_cols = list(art["base_feature_names"])
            mat = base_feats_df[base_cols].to_numpy(dtype=float)
            if use_prompt:
                if prompts is None:
                    raise ValueError("prompts required for Ridge with use_prompt_feature=True")
                p_ohe = pd.get_dummies(prompts.astype(str), dtype=float).reindex(
                    columns=art["all_prompts"], fill_value=0.0
                )
                mat = np.hstack([mat, p_ohe.to_numpy(dtype=float)])
            preds.append(np.asarray(art["model"].predict(art["scaler"].transform(mat)), dtype=float))
        else:
            raise ValueError(f"Unsupported model_kind: {model_kind}")
    return np.asarray(np.mean(preds, axis=0), dtype=float)


def compute_lgbm_tree_contributions(
    bundle_obj: dict[str, Any],
    base_feats_row: pd.DataFrame,
    essay_text: str,
    prompt_name: str | None = None,
) -> dict[str, float]:
    """Compute exact LightGBM TreeSHAP feature contributions averaged across 5 folds."""
    if str(bundle_obj["model_kind"]) != "lgbm_regressor":
        raise ValueError("TreeSHAP contributions require lgbm_regressor bundle")
    use_prompt = bool(bundle_obj["use_prompt_feature"])
    prompt_cats = bundle_obj.get("prompt_categories")
    texts = pd.Series([essay_text])
    prompts = pd.Series([prompt_name or ""]) if prompt_name is not None else None

    contrib_acc: dict[str, float] = {}
    n_folds = float(len(bundle_obj["artifacts"]))
    for art in bundle_obj["artifacts"]:
        x = _prepare_serve_frame(base_feats_row, art, texts, prompts, use_prompt, prompt_cats)
        raw_c = np.asarray(art["model"].predict(x, pred_contrib=True), dtype=float)[0]
        feat_names = list(art["feature_names"])
        for fn, val in zip(feat_names, raw_c[:-1], strict=True):
            contrib_acc[fn] = contrib_acc.get(fn, 0.0) + float(val) / n_folds
    return contrib_acc


def fit_oof_convex_blend(
    oof_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
) -> dict[str, float]:
    """Learn convex simplex weights minimizing MSE on OOF predictions (zero Val tuning)."""
    keys = list(oof_dict.keys())
    mat = np.column_stack([oof_dict[k] for k in keys])
    y_f = np.asarray(y_true, dtype=float)
    n_models = len(keys)
    w0 = np.full(n_models, 1.0 / n_models)

    def obj(w: np.ndarray) -> float:
        pred = mat @ w
        return float(np.mean((pred - y_f) ** 2))

    cons = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    bounds = [(0.0, 1.0)] * n_models
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons)
    weights = np.clip(res.x, 0.0, 1.0)
    weights = weights / max(float(weights.sum()), 1e-12)
    return {k: float(w) for k, w in zip(keys, weights, strict=True)}
