"""Controlled experiments on classifier reliance."""

from quietbias.audit import AuditReport, audit, audit_model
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
    "AuditReport",
    "Case",
    "Example",
    "PairScore",
    "Ranking",
    "SliceReport",
    "TextFinding",
    "TextPlan",
    "TextReport",
    "audit",
    "audit_model",
    "discover_errors",
    "formatting_edits",
    "plan_text",
    "rank_pairs",
    "scan_text",
]
