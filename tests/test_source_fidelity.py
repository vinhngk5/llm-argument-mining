"""Unit tests for source-fidelity verbatim copy vs. paraphrase detection."""

import pandas as pd

from aes_am.data.asap import SourcePromptData
from aes_am.features.source_fidelity import extract_source_fidelity_features


def test_copy_vs_paraphrase_separation() -> None:
    src_text = (
        "Autonomous vehicles rely on radar sensors and high-definition mapping to navigate "
        "urban intersections safely without human drivers intervening at traffic lights. "
        "Researchers warn that sudden winter snowstorms can temporarily blind optical cameras.\n\n"
        "Economists project that shared robotaxi fleets could lower household transportation "
        "expenses by reducing insurance premiums and parking infrastructure costs."
    )
    pdata = SourcePromptData(
        prompt_name="Driverless cars",
        grade_level=10,
        assignment="Argue whether driverless cars should be allowed.",
        combined_source_text=src_text,
        passages=(src_text,),
        paragraphs=tuple(src_text.split("\n\n")),
    )
    verbatim_essay = (
        "Autonomous vehicles rely on radar sensors and high-definition mapping to navigate "
        "urban intersections safely without human drivers intervening at traffic lights. "
        "Researchers warn that sudden winter snowstorms can temporarily blind optical cameras."
    )
    paraphrase_essay = (
        "Self-driving automobiles depend on digital street maps and radar hardware to cross "
        "busy city streets safely. However, heavy snow can obscure camera lenses in winter. "
        "Additionally, shared automated taxis may cut family travel budgets by lowering parking "
        "and insurance bills."
    )
    df = pd.DataFrame(
        [
            {"prompt_name": "Driverless cars", "full_text": verbatim_essay},
            {"prompt_name": "Driverless cars", "full_text": paraphrase_essay},
        ]
    )
    feats = extract_source_fidelity_features(df, {"Driverless cars": pdata})
    assert feats.loc[0, "copy6_ratio"] > 0.70
    assert feats.loc[1, "copy6_ratio"] < 0.05
    assert feats.loc[1, "non_copied_word_count"] > feats.loc[0, "non_copied_word_count"]
    assert feats.loc[1, "paraphrase_source_vocab_cov"] > feats.loc[0, "paraphrase_source_vocab_cov"]
    assert feats.loc[1, "src_para_coverage_15"] >= 0.50
