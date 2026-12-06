"""Integration tests for FastAPI Demo Web endpoints (mock miner backend)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("AES_DISABLE_MODULE_APP", "1")

import pandas as pd
from fastapi.testclient import TestClient

from aes_am.features.discourse_agg import ROLE_SLUG_MAP
from aes_am.inference import MinerPrediction, MinerSpan
from aes_am.web.app import create_app


class _MockWebMiner:
    device_label = "cpu-mock"
    available_folds = ["fold1_best"]

    def __init__(self) -> None:
        self.calls: list[str] = []

    def predict(self, essay_text: str, essay_id: str | None = None) -> MinerPrediction:
        return self.predict_mode(essay_text, miner_mode="fast_1fold", essay_id=essay_id)

    def predict_mode(
        self,
        essay_text: str,
        miner_mode: str = "fast_1fold",
        essay_id: str | None = None,
    ) -> MinerPrediction:
        del essay_id
        self.calls.append(miner_mode)
        agg: dict[str, float] = {
            "role_frac_O": 0.12,
            "role_total_spans": 4.0,
            "role_has_counterclaim_rebuttal": 1.0,
            "role_entropy": 0.80,
            "role_transition_count": 3.0,
            "role_transition_rate": 0.02,
            "eff_overall_p_ineff": 0.08,
            "eff_overall_p_adeq": 0.44,
            "eff_overall_p_eff": 0.48,
            "eff_overall_net_score": 0.40,
            "eff_effective_token_count": 120.0,
            "eff_ineffective_token_count": 18.0,
            "eff_effective_token_ratio": 0.42,
            "eff_ineffective_token_ratio": 0.06,
            "eff_entropy": 0.82,
        }
        for slug in ROLE_SLUG_MAP.values():
            agg[f"role_span_count_{slug}"] = 1.0
            agg[f"role_frac_{slug}"] = 0.12
            agg[f"role_mean_len_{slug}"] = 22.0
            agg[f"role_max_len_{slug}"] = 30.0
            agg[f"eff_mean_p_eff_{slug}"] = 0.48
            agg[f"eff_max_p_eff_{slug}"] = 0.78
            agg[f"eff_mean_p_ineff_{slug}"] = 0.08
            agg[f"eff_max_p_ineff_{slug}"] = 0.18
            agg[f"eff_net_score_{slug}"] = 0.40
        n = len(essay_text)
        spans = []
        if n > 20:
            mid = n // 2
            spans = [
                MinerSpan(0, mid, essay_text[:mid], "Position", "Effective", 0.06, 0.24, 0.70),
                MinerSpan(mid, n, essay_text[mid:], "Evidence", "Adequate", 0.10, 0.62, 0.28),
            ]
        return MinerPrediction(
            essay_agg=agg,
            sentence_probs=[
                {"sent_idx": 0.0, "p_role_evidence": 0.72, "p_eff_effective": 0.56, "p_eff_ineffective": 0.08},
                {"sent_idx": 1.0, "p_role_evidence": 0.64, "p_eff_effective": 0.48, "p_eff_ineffective": 0.10},
            ],
            spans=spans,
        )


def test_web_api_endpoints_and_all_three_modes() -> None:
    if not Path("outputs/v2/bundle/bundle_manifest.json").exists():
        return
    miner = _MockWebMiner()
    app = create_app(miner_backend=miner)

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "Neuro-Symbolic AES" in home.text

        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["benchmarks"]["private_test"]["n"] == 5164

        prompts = client.get("/api/prompts")
        assert prompts.status_code == 200
        pdata = prompts.json()
        assert len(pdata["prompts"]) == 7

        samples = client.get("/api/samples")
        assert samples.status_code == 200
        sdata = samples.json()
        assert len(sdata["asap_samples_by_prompt"]) == 7

        # Verify zero Private Test samples in demo_samples.json
        raw_test = pd.read_csv(
            "data/ASAP_2.0-main/ASAP_2_Final_github_test.csv",
            usecols=["essay_id", "pubpriv"],
            encoding="utf-8-sig",
            low_memory=False,
        )
        priv_ids = set(raw_test.loc[raw_test["pubpriv"].astype(str) == "private", "essay_id"].astype(str))
        for items in sdata["asap_samples_by_prompt"].values():
            for it in items:
                assert it["essay_id"] not in priv_ids

        sample_essay = sdata["asap_samples_by_prompt"]["Driverless cars"][1]["essay_text"]

        # 1. In-domain (fast_1fold)
        r_in = client.post(
            "/api/score",
            json={
                "essay_text": sample_essay,
                "mode": "in_domain",
                "miner_mode": "fast_1fold",
                "prompt_name": "Driverless cars",
            },
        )
        assert r_in.status_code == 200
        d_in = r_in.json()
        assert d_in["mode"] == "in_domain"
        assert 1 <= d_in["holistic_score"] <= 6
        assert len(d_in["thresholds"]) == 5
        assert d_in["confidence"]["level"] in {"Cao", "Trung bình", "Sát ngưỡng"}
        assert len(d_in["rubric_summary"]["facets"]) == 5
        assert d_in["timing_ms"]["total_ms"] >= 0.0

        # 2. Zero-shot custom prompt (ensemble_5fold)
        zs_ex = sdata["custom_examples"]["zero_shot_new_prompt"]
        r_zs = client.post(
            "/api/score",
            json={
                "essay_text": zs_ex["essay_text"],
                "source_text": zs_ex["source_text"],
                "prompt_name": zs_ex["prompt_name"],
                "assignment": zs_ex["assignment"],
                "mode": "zero_shot_new_prompt",
                "miner_mode": "ensemble_5fold",
            },
        )
        assert r_zs.status_code == 200
        d_zs = r_zs.json()
        assert d_zs["mode"] == "zero_shot_new_prompt"
        assert d_zs["active_scorer"].startswith("NS-PromptAgnostic")
        assert d_zs["source_analysis"]["n_paragraphs_total"] == 4

        # 3. Independent no-source
        ind_ex = sdata["custom_examples"]["independent_no_source"]
        r_ind = client.post(
            "/api/score",
            json={
                "essay_text": ind_ex["essay_text"],
                "prompt_name": ind_ex["prompt_name"],
                "mode": "independent_no_source",
            },
        )
        assert r_ind.status_code == 200
        d_ind = r_ind.json()
        assert d_ind["mode"] == "independent_no_source"
        assert d_ind["active_scorer"].startswith("NS-NoSource-Agnostic")

        # 4. Validation guards
        assert client.post("/api/score", json={"essay_text": "   "}).status_code == 422
        assert (
            client.post(
                "/api/score",
                json={"essay_text": "Short test essay.", "mode": "zero_shot_new_prompt", "source_text": ""},
            ).status_code
            == 422
        )
        assert miner.calls == ["fast_1fold", "ensemble_5fold", "fast_1fold"]
