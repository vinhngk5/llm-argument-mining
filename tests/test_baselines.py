"""Fast synthetic unit tests for traditional ML baselines & leakage guards (`T4.2a`, `AC-09`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from llm_aes.data.loader import FORBIDDEN_MODEL_COLUMNS
from llm_aes.evaluation.baselines import (
    BASELINE_MODEL_KEYS,
    CROSS_SPLIT_DUPLICATE_BASE_IDS,
    IN_PROMPT_NAMES,
    TRAIN_CONFLICT_BASE_ID,
    BaselinePredictionRecord,
    BaselineRunManifest,
    BaselineRunMetricsArtifact,
    BaselinesSuiteSummary,
    apply_qwk_thresholds,
    assert_feature_columns_leakage_free,
    build_cv_splits,
    extract_model_feature_frame,
    fit_qwk_thresholds,
    round_clip_scores,
    run_baselines_from_dataframes,
)


def _make_synthetic_essay(score: int, idx: int, prompt_name: str) -> str:
    """Create deterministic synthetic prose correlated with score & prompt."""
    vocab_bank = {
        1: "short simple basic idea",
        2: "some points about topic with minor detail",
        3: "clear argument supporting evidence and reasoning",
        4: "well developed explanation citing source details and examples",
        5: "thorough analytical argument synthesizing source evidence and counterclaims",
        6: "comprehensive sophisticated synthesis evaluating evidence counterarguments and nuanced reasoning",
    }
    base = vocab_bank[score]
    repeat = score * 2 + (idx % 3) + 1
    sentences = [f"In {prompt_name}, {base} ({idx}-{j})." for j in range(repeat)]
    return "\n\n".join(
        [
            " ".join(sentences[: max(1, len(sentences) // 2)]),
            " ".join(sentences[max(1, len(sentences) // 2) :]) or sentences[0],
        ]
    )


def _build_synthetic_asap_df() -> pd.DataFrame:
    """Build deterministic synthetic train/public/private dataset with anomaly rows."""
    rows: list[dict[str, object]] = []
    all_train_prompts = list(IN_PROMPT_NAMES[:3]) + ["Exploring Mars Extra"]
    eval_prompts = list(IN_PROMPT_NAMES[:3])

    ell_vals = ["Yes", "No", "NA"]
    econ_vals = ["Economically disadvantaged", "Not economically disadvantaged", "NA"]
    dis_vals = ["Not identified", "Identified", "NA"]
    gender_vals = ["M", "F", "NA"]
    race_vals = ["White", "Hispanic", "NA"]

    counter = 0
    # 144 train rows across 4 prompts x 6 scores x 6 replicates -> >=5 unique groups per stratum
    for prompt_idx, prompt_name in enumerate(all_train_prompts):
        for score in range(1, 7):
            for rep in range(6):
                counter += 1
                base_id = f"SYNTH_TR_{prompt_idx}_{score}_{rep}"
                essay_id = base_id
                # Inject synthetic within-train conflict pair on one row
                if counter == 1:
                    base_id = TRAIN_CONFLICT_BASE_ID
                    essay_id = TRAIN_CONFLICT_BASE_ID
                elif counter == 2:
                    base_id = TRAIN_CONFLICT_BASE_ID
                    essay_id = f"{TRAIN_CONFLICT_BASE_ID}_cleaned"
                elif counter == 3:
                    base_id = CROSS_SPLIT_DUPLICATE_BASE_IDS[0]
                    essay_id = f"{CROSS_SPLIT_DUPLICATE_BASE_IDS[0]}_cleaned"
                elif counter == 4:
                    base_id = CROSS_SPLIT_DUPLICATE_BASE_IDS[1]
                    essay_id = f"{CROSS_SPLIT_DUPLICATE_BASE_IDS[1]}_cleaned"

                text = _make_synthetic_essay(score, counter, prompt_name)
                wc = len(text.split())
                rows.append(
                    {
                        "essay_id": essay_id,
                        "base_essay_id": base_id,
                        "partition": "official_train",
                        "score": str(score),
                        "score_int": score,
                        "prompt_name": prompt_name,
                        "assignment": "NA" if counter == 5 else f"Prompt {prompt_name}",
                        "assignment_for_prompt": f"Prompt {prompt_name}",
                        "full_text": text,
                        "prompt_essay_text": text,
                        "computed_word_count": wc,
                        "paragraph_count": 2,
                        "essay_word_count": str(
                            wc + 99
                        ),  # intentionally skewed raw column
                        "set": "train",
                        "pubpriv": "0",
                        "economically_disadvantaged": econ_vals[counter % 3],
                        "student_disability_status": dis_vals[counter % 3],
                        "ell_status": ell_vals[counter % 3],
                        "race_ethnicity": race_vals[counter % 3],
                        "gender": gender_vals[counter % 3],
                        "grade_level": "8",
                        "grade_level_int": 8,
                        "task": "Text dependent",
                    }
                )

    # 30 public val rows + 30 private test rows (including cross-split duplicate base IDs)
    for part_name, pubpriv_val, dup_base_id in (
        ("official_public_val", "public", CROSS_SPLIT_DUPLICATE_BASE_IDS[0]),
        ("official_private_test", "private", CROSS_SPLIT_DUPLICATE_BASE_IDS[1]),
    ):
        for idx in range(30):
            counter += 1
            prompt_name = eval_prompts[idx % len(eval_prompts)]
            score = (idx % 6) + 1
            base_id = dup_base_id if idx == 0 else f"SYNTH_{pubpriv_val}_{idx}"
            essay_id = base_id
            text = _make_synthetic_essay(score, counter, prompt_name)
            wc = len(text.split())
            rows.append(
                {
                    "essay_id": essay_id,
                    "base_essay_id": base_id,
                    "partition": part_name,
                    "score": str(score),
                    "score_int": score,
                    "prompt_name": prompt_name,
                    "assignment": f"Prompt {prompt_name}",
                    "assignment_for_prompt": f"Prompt {prompt_name}",
                    "full_text": text,
                    "prompt_essay_text": text,
                    "computed_word_count": wc,
                    "paragraph_count": 2,
                    "essay_word_count": str(wc + 77),
                    "set": "test",
                    "pubpriv": pubpriv_val,
                    "economically_disadvantaged": econ_vals[counter % 3],
                    "student_disability_status": dis_vals[counter % 3],
                    "ell_status": ell_vals[counter % 3],
                    "race_ethnicity": race_vals[counter % 3],
                    "gender": gender_vals[counter % 3],
                    "grade_level": "10",
                    "grade_level_int": 10,
                    "task": "Text dependent",
                }
            )
    return pd.DataFrame(rows)


def test_leakage_guards_reject_every_forbidden_and_target_column() -> None:
    """Explicitly reject demographics, split keys, raw `essay_word_count`, and targets."""
    for forbidden_col in sorted(FORBIDDEN_MODEL_COLUMNS):
        with pytest.raises(AssertionError):
            assert_feature_columns_leakage_free(["computed_word_count", forbidden_col])

    for target_col in ("score", "score_int", "partition"):
        with pytest.raises(AssertionError):
            assert_feature_columns_leakage_free(["prompt_name", target_col])

    df = _build_synthetic_asap_df()
    projected = extract_model_feature_frame(df)
    assert set(projected.columns) == {
        "prompt_name",
        "prompt_essay_text",
        "computed_word_count",
        "paragraph_count",
    }
    assert FORBIDDEN_MODEL_COLUMNS.isdisjoint(projected.columns)


def test_qwk_threshold_tuning_and_application() -> None:
    """`fit_qwk_thresholds` yields 5 strictly increasing cutoffs and handles edge cases."""
    rng = np.random.default_rng(42)
    y_true = np.repeat(np.arange(1, 7), 40)
    # Compressed continuous predictions (typical Ridge regression shrinkage toward mean)
    y_cont = 2.1 + 0.45 * y_true + rng.normal(0.0, 0.12, size=len(y_true))

    thresholds = fit_qwk_thresholds(y_true, y_cont)
    assert len(thresholds) == 5
    assert all(thresholds[i] < thresholds[i + 1] for i in range(4))

    tuned_preds = apply_qwk_thresholds(y_cont, thresholds)
    rc_preds = round_clip_scores(y_cont)
    assert tuned_preds.min() >= 1
    assert tuned_preds.max() <= 6
    assert rc_preds.min() >= 1
    assert rc_preds.max() <= 6

    # Constant label fallback returns canonical (1.5, 2.5, 3.5, 4.5, 5.5)
    assert fit_qwk_thresholds(np.ones(10, dtype=int), np.ones(10)) == (
        1.5,
        2.5,
        3.5,
        4.5,
        5.5,
    )
    with pytest.raises(ValueError):
        apply_qwk_thresholds([1.0, 2.0], [1.5, 2.5, 2.5, 4.5, 5.5])


def test_stratified_group_cv_keeps_base_essay_groups_intact() -> None:
    """5-fold `StratifiedGroupKFold` never splits duplicate `base_essay_id` across train/val."""
    df = _build_synthetic_asap_df()
    train_df = df.loc[df["partition"] == "official_train"].reset_index(drop=True)
    folds = build_cv_splits(train_df, n_splits=5, seed=42)
    assert len(folds) == 5

    val_covered: list[int] = []
    for tr_idx, va_idx in folds:
        tr_groups = set(train_df.iloc[tr_idx]["base_essay_id"].astype(str))
        va_groups = set(train_df.iloc[va_idx]["base_essay_id"].astype(str))
        assert tr_groups.isdisjoint(va_groups)
        val_covered.extend(va_idx.tolist())
    assert sorted(val_covered) == list(range(len(train_df)))


def test_run_baselines_end_to_end_synthetic_and_sensitivity(tmp_path: Path) -> None:
    """Train & evaluate all 4 baselines on synthetic data, writing valid JSONL/JSON artifacts."""
    df = _build_synthetic_asap_df()
    df_snapshot = df.copy(deep=True)

    runs_dir = tmp_path / "runs"
    summary = run_baselines_from_dataframes(
        df,
        runs_dir=runs_dir,
        models=BASELINE_MODEL_KEYS,
        n_splits=5,
        seed=42,
        include_fairness=True,
    )

    # Zero mutation of input DataFrame
    pd.testing.assert_frame_equal(df, df_snapshot)

    summary_path = runs_dir / "baselines_summary.json"
    assert summary_path.exists()
    loaded_suite = BaselinesSuiteSummary.model_validate_json(
        summary_path.read_text(encoding="utf-8")
    )
    assert loaded_suite.partition_counts == {
        "official_train": 144,
        "official_public_val": 30,
        "official_private_test": 30,
    }
    assert set(loaded_suite.models.keys()) == set(BASELINE_MODEL_KEYS)
    assert summary.models.keys() == loaded_suite.models.keys()

    for model_key in BASELINE_MODEL_KEYS:
        entry = loaded_suite.models[model_key]
        assert entry.oof_cv.all_prompts.n_essays == 144
        assert entry.oof_cv.in_prompts.n_essays == 108

        # Sensitivity analysis: official_full (144 -> 30), eval_excl (144 -> 29), clean_refit (140 -> 29)
        assert len(entry.sensitivity) == 6
        scen_map = {(s.scenario, s.partition): s for s in entry.sensitivity}
        assert scen_map[("official_full", "official_public_val")].n_train == 144
        assert scen_map[("official_full", "official_public_val")].n_eval == 30
        assert scen_map[("eval_excl_cross_split", "official_public_val")].n_eval == 29
        assert (
            scen_map[("clean_train_refit_and_eval_excl", "official_public_val")].n_train
            == 140
        )
        assert (
            scen_map[
                ("clean_train_refit_and_eval_excl", "official_private_test")
            ].n_eval
            == 29
        )
        assert (
            scen_map[
                ("clean_train_refit_and_eval_excl", "official_public_val")
            ].delta_qwk_vs_official
            is not None
        )

        for part_short, expected_n in (("public_val", 30), ("private_test", 30)):
            run_dir = runs_dir / f"baseline_{model_key}_{part_short}"
            assert (run_dir / "predictions.jsonl").exists()
            assert (run_dir / "failures.jsonl").exists()
            assert (run_dir / "failures.jsonl").stat().st_size == 0
            assert (run_dir / "manifest.json").exists()
            assert (run_dir / "metrics.json").exists()

            pred_lines = (
                (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            )
            assert len(pred_lines) == expected_n
            first_rec = BaselinePredictionRecord.model_validate_json(pred_lines[0])
            assert first_rec.parse_status == "ok"
            assert first_rec.retries == 0
            assert first_rec.parsed_payload is not None
            assert set(first_rec.parsed_payload.keys()) == {
                "raw_continuous",
                "pred_round_clip",
                "pred_threshold_tuned",
            }

            manifest = BaselineRunManifest.model_validate_json(
                (run_dir / "manifest.json").read_text(encoding="utf-8")
            )
            assert manifest.summary.n_total == expected_n
            assert manifest.summary.n_failed == 0
            assert manifest.summary.scoring_success_rate == 1.0

            metrics_obj = BaselineRunMetricsArtifact.model_validate_json(
                (run_dir / "metrics.json").read_text(encoding="utf-8")
            )
            assert metrics_obj.oof_threshold_tuned.overall.n_evaluated == expected_n
            assert metrics_obj.round_clip.overall.n_evaluated == expected_n
            assert metrics_obj.oof_threshold_tuned.fairness is not None
            assert "ell_status" in metrics_obj.oof_threshold_tuned.fairness.by_attribute
            # Ensure "NA" stratum is retained in fairness report
            ell_groups = {
                row.group_value
                for row in metrics_obj.oof_threshold_tuned.fairness.by_attribute[
                    "ell_status"
                ]
            }
            assert "NA" in ell_groups
            # Verify valid JSON structure on disk
            raw_json = json.loads(
                (run_dir / "metrics.json").read_text(encoding="utf-8")
            )
            assert raw_json["primary_prediction_mode"] == "oof_threshold_tuned"


def test_b0b_ordinal_handles_missing_score_class_safely(tmp_path: Path) -> None:
    """If a synthetic dataset omits score 6, `b0b_ordinal` handles single-class `y >= 6` cleanly."""
    df = _build_synthetic_asap_df()
    df_no_6 = df.loc[df["score_int"] != 6].copy().reset_index(drop=True)
    # Keep enough train rows for 5 folds by ensuring each prompt-score has >= 4 rows (already true)
    summary = run_baselines_from_dataframes(
        df_no_6,
        runs_dir=tmp_path / "runs_no6",
        models=("b0b_ordinal",),
        n_splits=5,
        seed=42,
        include_fairness=False,
    )
    assert "b0b_ordinal" in summary.models
    assert summary.models["b0b_ordinal"].public_val_qwk_tuned is not None
