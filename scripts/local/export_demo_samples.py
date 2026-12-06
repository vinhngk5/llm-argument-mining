"""Export leak-free Demo Web sample essays (Public Val for 5 IN* prompts, Train for 2 train-only prompts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from aes_am.data import load_source_texts

ZERO_SHOT_EXAMPLE: dict[str, Any] = {
    "id": "custom_solar_microgrid",
    "label": "Ví dụ Đề mới — Lưới điện Mặt trời Đô thị (Zero-Shot)",
    "prompt_name": "Urban Solar Microgrids",
    "assignment": (
        "Read the passage about urban solar microgrids. Write an argumentative essay explaining "
        "whether cities should invest in neighborhood solar microgrids despite their upfront cost, "
        "using evidence from the source text."
    ),
    "source_text": (
        "Traditional power grids rely on distant centralized power plants and long high-voltage transmission "
        "lines to deliver electricity to urban neighborhoods. When severe storms, heatwaves, or fallen trees "
        "damage a single major transmission corridor, thousands of households can lose power simultaneously "
        "for days.\n\n"
        "Neighborhood solar microgrids offer a decentralized alternative by pairing rooftop photovoltaic panels "
        "with community-scale battery storage. During normal grid conditions, these microgrids supply clean "
        "daytime electricity and lower peak afternoon demand on municipal utilities. During blackouts, automated "
        "switches disconnect the local network from the damaged main grid so clinics, elevators, and refrigeration "
        "units stay energized.\n\n"
        "Critics note that building microgrids requires substantial upfront capital for lithium-iron-phosphate "
        "batteries, smart inverters, and grid-isolation hardware. Municipal budget analysts point out that "
        "low-income neighborhoods may struggle to recoup installation expenses unless state grants or tiered "
        "utility rebates offset initial hardware costs.\n\n"
        "Longitudinal pilot projects in several coastal cities suggest that resilience savings can outweigh "
        "early expenses over a ten-year horizon. Communities that avoided spoiled food, medical disruptions, "
        "and backup diesel generator fuel during extreme weather recovered nearly forty percent more value "
        "than electricity bill reductions alone."
    ),
    "essay_text": (
        "Extreme weather events increasingly expose the fragility of aging urban power infrastructure. "
        "Cities should actively invest in neighborhood solar microgrids because their long-term resilience "
        "benefits and daily peak-load savings far outweigh the initial installation expense.\n\n"
        "First, decentralized solar networks protect essential community services when centralized grids fail. "
        "Because traditional grids depend on distant generation stations and long transmission lines, one storm "
        "can leave entire districts without power for days. In contrast, solar microgrids use automated switches "
        "to isolate themselves from the damaged main line, keeping neighborhood clinics, refrigeration, and building "
        "elevators running during blackouts. Furthermore, under everyday conditions, pairing rooftop solar with "
        "shared battery storage reduces strain on municipal utilities during peak afternoon demand.\n\n"
        "Admittedly, skeptics argue that smart inverters, battery storage, and isolation hardware require heavy "
        "upfront capital that could strain municipal budgets or burden lower-income residents. However, evaluating "
        "microgrids purely on first-year hardware expenses ignores the hidden economic cost of blackouts. Pilot "
        "programs in coastal cities found that avoiding spoiled food, diesel fuel, and medical emergencies added "
        "forty percent more economic value beyond standard utility bill savings over a decade. Targeted state "
        "grants can bridge the initial financing gap in vulnerable neighborhoods.\n\n"
        "Therefore, municipal governments should treat solar microgrids not as an optional luxury, but as vital "
        "infrastructure that protects both urban budgets and public safety."
    ),
}

INDEPENDENT_EXAMPLE: dict[str, Any] = {
    "id": "custom_remote_work_ielts",
    "label": "Ví dụ Tự do (IELTS Writing Task 2) — Làm việc từ xa (Không nguồn)",
    "prompt_name": "Remote Work and Urban Communities",
    "assignment": (
        "Many companies now allow employees to work from home permanently. Do the advantages of "
        "widespread remote work outweigh the disadvantages for society?"
    ),
    "essay_text": (
        "The rapid expansion of digital collaboration tools has enabled many organizations to transition toward "
        "permanent remote work. While critics worry that telecommuting weakens workplace cohesion and harms "
        "downtown retail economies, the broader societal benefits in productivity, environmental sustainability, "
        "and regional equity clearly outweigh the drawbacks.\n\n"
        "First, reducing daily commuting directly benefits both public health and climate goals. Millions of "
        "office workers previously spent up to two hours per day in congested traffic, burning fossil fuels and "
        "experiencing chronic stress. When employees work from home even three or four days a week, metropolitan "
        "carbon emissions drop noticeably and parents gain valuable time for childcare and exercise. Moreover, "
        "remote roles allow skilled professionals to remain in smaller towns rather than crowding into expensive "
        "capital cities, easing urban housing pressure.\n\n"
        "Admittedly, permanent remote arrangements can create social isolation for young workers who rely on "
        "informal mentorship from senior colleagues, and coffee shops or transit agencies in central business "
        "districts may see lower weekday revenue. However, these challenges stem from outdated management and "
        "zoning habits rather than an inherent flaw in remote work. Forward-looking companies already counter "
        "isolation through structured weekly team workshops and quarterly retreats, while cities can convert "
        "underused office towers into mixed-income housing and neighborhood cultural hubs.\n\n"
        "In conclusion, although telecommuting requires thoughtful adaptation from employers and city planners, "
        "it represents a net positive shift toward cleaner cities and healthier work-life balance."
    ),
}


def _pick_tier_sample(sub: pd.DataFrame, target_scores: tuple[int, ...], used_ids: set[str]) -> dict[str, Any]:
    cand = sub[sub["score"].isin(target_scores) & (~sub["essay_id"].astype(str).isin(used_ids))].copy()
    if cand.empty:
        cand = sub[~sub["essay_id"].astype(str).isin(used_ids)].copy()
    cand["wc"] = cand["full_text"].astype(str).map(lambda s: len(s.split()))
    sweet = cand[(cand["wc"] >= 140) & (cand["wc"] <= 420)]
    pool = sweet if not sweet.empty else cand
    target_wc = 260
    pool = pool.assign(_dist=(pool["wc"] - target_wc).abs()).sort_values(["_dist", "essay_id"])
    row = pool.iloc[0]
    used_ids.add(str(row["essay_id"]))
    return {
        "essay_id": str(row["essay_id"]),
        "base_essay_id": str(row["base_essay_id"]),
        "prompt_name": str(row["prompt_name"]),
        "human_score": int(row["score"]),
        "word_count": int(row["wc"]),
        "essay_text": str(row["full_text"]),
    }


def main() -> None:
    val_df = pd.read_parquet("data/processed/v2/asap_public_val.parquet")
    tr_df = pd.read_parquet("data/processed/v2/asap_train_folds.parquet")
    raw_test = pd.read_csv(
        "data/ASAP_2.0-main/ASAP_2_Final_github_test.csv",
        usecols=["essay_id", "pubpriv"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    priv_rows = raw_test.loc[raw_test["pubpriv"].astype(str) == "private", "essay_id"].astype(str)
    priv_ids = set(priv_rows.tolist()) | {eid.removesuffix("_cleaned") for eid in priv_rows.tolist()}

    source_texts = load_source_texts("data/processed/source_texts.json")
    asap_prompts = sorted(source_texts.keys())

    samples_by_prompt: dict[str, list[dict[str, Any]]] = {}
    used_ids: set[str] = set()
    tier_specs = [
        ("low", "Điểm thấp", (1, 2)),
        ("mid", "Trung bình", (3, 4)),
        ("high", "Điểm cao", (5, 6)),
    ]

    for pname in asap_prompts:
        val_sub = val_df[val_df["prompt_name"].astype(str) == pname]
        if len(val_sub) > 0:
            src_df = val_sub
            split_name = "official_public_val"
        else:
            src_df = tr_df[tr_df["prompt_name"].astype(str) == pname]
            split_name = "official_train"

        items: list[dict[str, Any]] = []
        for tier_key, tier_label, score_targets in tier_specs:
            picked = _pick_tier_sample(src_df, score_targets, used_ids)
            assert picked["essay_id"] not in priv_ids, f"Private Test leak detected: {picked['essay_id']}"
            assert picked["base_essay_id"] not in priv_ids, f"Private Test leak detected: {picked['base_essay_id']}"
            picked["tier"] = tier_key
            picked["tier_label"] = tier_label
            picked["split"] = split_name
            items.append(picked)
        samples_by_prompt[pname] = items

    out_payload = {
        "schema_version": "1.0",
        "asap_samples_by_prompt": samples_by_prompt,
        "custom_examples": {
            "zero_shot_new_prompt": ZERO_SHOT_EXAMPLE,
            "independent_no_source": INDEPENDENT_EXAMPLE,
        },
    }
    out_path = Path("outputs/v2/bundle/demo_samples.json")
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    total_asap = sum(len(v) for v in samples_by_prompt.values())
    print(f"Exported {total_asap} leak-free ASAP samples across {len(samples_by_prompt)} prompts -> {out_path}")


if __name__ == "__main__":
    main()
