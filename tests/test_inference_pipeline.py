"""Unit tests for Inference Pipeline (3 modes, TreeSHAP, copy spans) & Private Test freeze guard."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aes_am.data.asap import load_source_texts
from aes_am.data.persuade import EFF_NAMES, ROLE_NAMES
from aes_am.features.discourse_agg import ROLE_SLUG_MAP
from aes_am.inference import EssayScoringPipeline, MinerPrediction, MinerSpan
from aes_am.models import run_cv_lgbm_regressor, run_cv_ordinal_lgbm, run_cv_ridge

ROOT = Path(__file__).resolve().parents[1]


class _MockMinerBackend:
    """Deterministic lightweight mock miner for CPU unit testing."""

    def predict(self, essay_text: str, essay_id: str | None = None) -> MinerPrediction:
        del essay_id
        agg: dict[str, float] = {
            "role_frac_O": 0.05,
            "role_total_spans": 4.0,
            "role_has_counterclaim_rebuttal": 1.0,
            "role_entropy": 0.85,
            "role_transition_count": 3.0,
            "role_transition_rate": 0.02,
            "eff_overall_p_ineff": 0.08,
            "eff_overall_p_adeq": 0.52,
            "eff_overall_p_eff": 0.40,
            "eff_overall_net_score": 0.32,
            "eff_effective_token_count": 60.0,
            "eff_ineffective_token_count": 10.0,
            "eff_effective_token_ratio": 0.40,
            "eff_ineffective_token_ratio": 0.07,
            "eff_entropy": 0.72,
        }
        for rname in ROLE_NAMES:
            slug = ROLE_SLUG_MAP[rname]
            agg[f"role_span_count_{slug}"] = 1.0
            agg[f"role_frac_{slug}"] = 0.13
            agg[f"role_mean_len_{slug}"] = 20.0
            agg[f"role_max_len_{slug}"] = 25.0
            agg[f"eff_mean_p_eff_{slug}"] = 0.40
            agg[f"eff_max_p_eff_{slug}"] = 0.60
            agg[f"eff_mean_p_ineff_{slug}"] = 0.08
            agg[f"eff_max_p_ineff_{slug}"] = 0.12
            agg[f"eff_net_score_{slug}"] = 0.32

        mid = max(1, len(essay_text) // 2)
        spans = [
            MinerSpan(0, mid, essay_text[:mid], "Claim", EFF_NAMES[2], 0.05, 0.35, 0.60),
            MinerSpan(mid, len(essay_text), essay_text[mid:], "Evidence", EFF_NAMES[1], 0.10, 0.70, 0.20),
        ]
        sent_probs = [
            {"sent_idx": 0.0, "p_role_evidence": 0.20, "p_eff_effective": 0.55, "p_eff_ineffective": 0.05},
            {"sent_idx": 1.0, "p_role_evidence": 0.80, "p_eff_effective": 0.45, "p_eff_ineffective": 0.08},
        ]
        return MinerPrediction(essay_agg=agg, sentence_probs=sent_probs, spans=spans)


def _build_tiny_mock_bundle(tmp_path: Path) -> Path:
    rng = np.random.default_rng(42)
    n = 40
    st = load_source_texts(ROOT / "data/processed/source_texts.json")
    prompts = pd.Series(list(st.keys()) * 6)[:n].reset_index(drop=True)
    texts = pd.Series([f"Autonomous vehicles use radar sensors and mapping. Essay sample {i}." for i in range(n)])
    y = rng.integers(1, 7, size=n)
    folds = np.array([i % 5 for i in range(n)], dtype=int)

    # Match exact feature columns used by pipeline
    mock_miner = _MockMinerBackend()
    sample_pred = mock_miner.predict(texts.iloc[0])
    from aes_am.features import (
        assemble_discourse_features,
        extract_essay_surface_features,
        extract_source_fidelity_features,
    )

    df_toy = pd.DataFrame(
        {
            "essay_id": [f"E{i}" for i in range(n)],
            "prompt_name": prompts,
            "full_text": texts,
        }
    )
    src_df = extract_source_fidelity_features(df_toy, st)
    surf_df = extract_essay_surface_features(df_toy, copy6_ratios=src_df["copy6_ratio"])
    agg_df = pd.DataFrame([{"essay_id": f"E{i}", **sample_pred.essay_agg} for i in range(n)])
    sent_df = pd.DataFrame(
        [{"essay_id": f"E{i}", **sp} for i in range(n) for sp in sample_pred.sentence_probs]
    )
    disc_df, r_cols, e_cols = assemble_discourse_features(df_toy, agg_df, sent_df, st)
    ss_df = pd.concat([src_df, surf_df], axis=1) + rng.normal(0, 0.01, size=(n, src_df.shape[1] + surf_df.shape[1]))
    full_df = pd.concat([ss_df, disc_df[r_cols + e_cols]], axis=1)

    surf_no_src = [c for c in surf_df.columns if c != "non_copied_unique_word_count"]
    disc_no_src = [
        c
        for c in (r_cols + e_cols)
        if c not in {"non_copied_effective_evidence_frac", "copied_evidence_frac", "non_copied_eff_evidence_score"}
    ]
    nosrc_df = pd.concat([ss_df[surf_no_src], disc_df[disc_no_src]], axis=1)

    cfg_lgb = {"n_estimators": 10, "num_leaves": 7, "min_child_samples": 2, "early_stopping_rounds": 5, "n_jobs": 1}
    cfg_tf = {"tfidf_max_features": 50, "svd_components": 4, "tfidf_min_df": 1}

    r_s0 = run_cv_lgbm_regressor("S0", ss_df, y, prompts, folds, use_tfidf_svd=True, texts_train=texts, tfidf_cfg=cfg_tf, lgbm_cfg=cfg_lgb, return_artifacts=True)
    r_pure = run_cv_lgbm_regressor("Pure", full_df, y, prompts, folds, use_tfidf_svd=False, lgbm_cfg=cfg_lgb, return_artifacts=True)
    r_hyb = run_cv_lgbm_regressor("Hyb", full_df, y, prompts, folds, use_tfidf_svd=True, texts_train=texts, tfidf_cfg=cfg_tf, lgbm_cfg=cfg_lgb, return_artifacts=True)
    r_ord = run_cv_ordinal_lgbm("Ord", full_df, y, prompts, folds, use_tfidf_svd=True, texts_train=texts, tfidf_cfg=cfg_tf, lgbm_cfg=cfg_lgb, return_artifacts=True)
    r_ridge = run_cv_ridge("Ridge", full_df, y, prompts, folds, return_artifacts=True)
    r_agn = run_cv_lgbm_regressor("Agn", full_df, y, prompts, folds, use_prompt_feature=False, lgbm_cfg=cfg_lgb, return_artifacts=True)
    r_nosrc = run_cv_lgbm_regressor("NoSrc", nosrc_df, y, prompts, folds, use_prompt_feature=False, lgbm_cfg=cfg_lgb, return_artifacts=True)

    bdir = tmp_path / "bundle"
    for sub in ("in_domain", "zero_shot", "independent"):
        (bdir / sub).mkdir(parents=True, exist_ok=True)
    for rel, obj, kind, up in [
        ("in_domain/s0_source_lgbm.joblib", r_s0, "lgbm_regressor", True),
        ("in_domain/ns_pure.joblib", r_pure, "lgbm_regressor", True),
        ("in_domain/ns_hybrid_lgbm.joblib", r_hyb, "lgbm_regressor", True),
        ("in_domain/ns_hybrid_ordinal.joblib", r_ord, "ordinal_lgbm", True),
        ("in_domain/ns_ridge.joblib", r_ridge, "ridge", True),
        ("zero_shot/ns_prompt_agnostic.joblib", r_agn, "lgbm_regressor", False),
        ("independent/ns_no_source_agnostic.joblib", r_nosrc, "lgbm_regressor", False),
    ]:
        joblib.dump(
            {
                "name": obj.name,
                "model_kind": kind,
                "use_prompt_feature": up,
                "prompt_categories": obj.prompt_categories,
                "feature_names": obj.feature_names,
                "artifacts": obj.artifacts,
            },
            bdir / rel,
        )

    th_block = {"type": "global", "global_thresholds": [1.5, 2.5, 3.5, 4.5, 5.5]}
    thresholds = {
        k: {"QWK": th_block, "MeanPreserving": th_block}
        for k in ("NS-Blend", "NS-PromptAgnostic", "NS-NoSource-Agnostic")
    }
    (bdir / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
    (bdir / "blend_weights.json").write_text(
        json.dumps(
            {
                "convex_blend": {
                    "S0-Source-LGBM": 0.2,
                    "NS-Pure": 0.2,
                    "NS-Hybrid-LGBM": 0.2,
                    "NS-Hybrid-Ordinal": 0.2,
                    "NS-Ridge": 0.2,
                }
            }
        ),
        encoding="utf-8",
    )
    (bdir / "bundle_manifest.json").write_text(json.dumps({"bundle_version": "test-v2"}), encoding="utf-8")
    return bdir


def test_pipeline_all_three_modes_and_treeshap(tmp_path: Path) -> None:
    bdir = _build_tiny_mock_bundle(tmp_path)
    pipe = EssayScoringPipeline(bdir, ROOT / "data/processed/source_texts.json", _MockMinerBackend())

    # 1. In-domain ASAP prompt (checks TreeSHAP on categorical prompt_cat too!)
    res_in = pipe.score_essay(
        "According to the article, driverless cars can reduce traffic accidents. However, winter snow creates sensor issues.",
        prompt_name="Driverless cars",
    )
    assert res_in["mode"] == "in_domain"
    assert 1 <= res_in["holistic_score"] <= 6
    assert len(res_in["argument_spans"]) == 2
    assert len(res_in["top_explanations"]) > 0

    # 2. Zero-shot custom source text (checks verbatim copy span highlighting!)
    custom_src = (
        "Solar microgrids supply reliable electricity to rural hospitals during severe tropical storms. "
        "Battery storage reduces diesel generator fuel expenses across island communities."
    )
    res_zs = pipe.score_essay(
        "Solar microgrids supply reliable electricity to rural hospitals during severe tropical storms. "
        "Expanding clean solar batteries cuts hospital power outages.",
        source_text=custom_src,
        prompt_name="Rural Solar Microgrids",
    )
    assert res_zs["mode"] == "zero_shot_new_prompt"
    assert 1 <= res_zs["holistic_score"] <= 6
    assert len(res_zs["source_analysis"]["verbatim_copy_spans"]) >= 1
    assert res_zs["source_analysis"]["n_paragraphs_covered"] >= 1
    assert len(res_zs["top_explanations"]) > 0

    # 3. Independent mode (no source text)
    res_indep = pipe.score_essay(
        "Students should wear school uniforms because uniforms reduce peer pressure and improve focus in class."
    )
    assert res_indep["mode"] == "independent_no_source"
    assert 1 <= res_indep["holistic_score"] <= 6
    assert len(res_indep["top_explanations"]) > 0


def test_private_test_script_requires_confirm_freeze() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/local/eval_private_test.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "confirm-freeze" in proc.stderr.lower() or "refused" in proc.stderr.lower()
