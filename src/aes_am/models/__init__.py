"""Scoring models and calibration subpackage."""

from aes_am.models.calibration import (
    PromptAwareThresholds,
    apply_thresholds,
    compute_qwk,
    fit_global_thresholds,
    fit_prompt_aware_thresholds,
    round_clip,
    select_prompt_calibration_alpha_oof,
)
from aes_am.models.scorers import (
    CVModelResult,
    assert_no_demographic_leakage,
    build_fold_tfidf_svd,
    compute_lgbm_tree_contributions,
    fit_oof_convex_blend,
    predict_from_bundle_artifact,
    run_cv_lgbm_regressor,
    run_cv_ordinal_lgbm,
    run_cv_ridge,
)

__all__ = [
    "CVModelResult",
    "PromptAwareThresholds",
    "apply_thresholds",
    "assert_no_demographic_leakage",
    "build_fold_tfidf_svd",
    "compute_lgbm_tree_contributions",
    "compute_qwk",
    "fit_global_thresholds",
    "fit_oof_convex_blend",
    "fit_prompt_aware_thresholds",
    "predict_from_bundle_artifact",
    "round_clip",
    "run_cv_lgbm_regressor",
    "run_cv_ordinal_lgbm",
    "run_cv_ridge",
    "select_prompt_calibration_alpha_oof",
]
