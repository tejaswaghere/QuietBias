"""Controlled experiments on classifier reliance."""

from quietbias.adjustment import AdjustedGap, adjust_errors, length_band
from quietbias.audit import AuditReport, audit, audit_model
from quietbias.decisions import DecisionChange, compare_decisions
from quietbias.ranking import PairScore, Ranking, rank_pairs
from quietbias.slices import Example, SliceReport, discover_errors
from quietbias.text import (
    Case,
    TextFinding,
    TextPlan,
    TextReport,
    formatting_edits,
    plan_text,
    scan_text,
)

__all__ = [
    "AdjustedGap",
    "AuditReport",
    "Case",
    "DecisionChange",
    "Example",
    "PairScore",
    "Ranking",
    "SliceReport",
    "TextFinding",
    "TextPlan",
    "TextReport",
    "adjust_errors",
    "audit",
    "audit_model",
    "compare_decisions",
    "discover_errors",
    "formatting_edits",
    "length_band",
    "plan_text",
    "rank_pairs",
    "scan_text",
]
