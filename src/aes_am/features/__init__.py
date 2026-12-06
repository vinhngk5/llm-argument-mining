"""Feature engineering modules."""

from aes_am.features.discourse_agg import (
    assemble_discourse_features,
    split_discourse_feature_columns,
)
from aes_am.features.essay_surface import extract_essay_surface_features
from aes_am.features.source_fidelity import (
    build_adhoc_source_prompt_data,
    build_all_source_indices,
    extract_source_fidelity_features,
    extract_verbatim_copy_spans_and_coverage,
    sentence_copy6_ratios,
)

__all__ = [
    "assemble_discourse_features",
    "build_adhoc_source_prompt_data",
    "build_all_source_indices",
    "extract_essay_surface_features",
    "extract_source_fidelity_features",
    "extract_verbatim_copy_spans_and_coverage",
    "sentence_copy6_ratios",
    "split_discourse_feature_columns",
]
