"""Canonical PERSUADE 2.0 discourse role and effectiveness labels for inference."""

from __future__ import annotations

ROLE_NAMES: tuple[str, ...] = (
    "Lead",
    "Position",
    "Claim",
    "Counterclaim",
    "Rebuttal",
    "Evidence",
    "Concluding Statement",
)

EFF_NAMES: tuple[str, ...] = ("Ineffective", "Adequate", "Effective")
