"""Controlled experiments on classifier reliance."""

from quietbias.adjustment import AdjustedGap, adjust_errors, length_band
from quietbias.audit import AuditReport, audit, audit_model
from quietbias.budget import Candidate, Screening, screen_pairs
from quietbias.decisions import DecisionChange, compare_by_class, compare_decisions
from quietbias.groups import GroupReport, compare_groups
from quietbias.overlap import OverlapReport, audit_overlap
from quietbias.ranking import PairScore, Ranking, rank_pairs
from quietbias.slices import Example, SliceReport, discover_errors
from quietbias.sources import SourceReport, SourceRow, audit_sources
from quietbias.text import (
    Case,
    TextFinding,
    TextPlan,
    TextReport,
    formatting_edits,
    plan_text,
    scan_text,
)
from quietbias.totals import TotalsReport, audit_totals

__all__ = [
    "AdjustedGap",
    "AuditReport",
    "Candidate",
    "Case",
    "DecisionChange",
    "Example",
    "GroupReport",
    "OverlapReport",
    "PairScore",
    "Ranking",
    "Screening",
    "SliceReport",
    "SourceReport",
    "SourceRow",
    "TextFinding",
    "TextPlan",
    "TextReport",
    "TotalsReport",
    "adjust_errors",
    "audit",
    "audit_model",
    "audit_overlap",
    "audit_sources",
    "audit_totals",
    "compare_by_class",
    "compare_decisions",
    "compare_groups",
    "discover_errors",
    "formatting_edits",
    "length_band",
    "plan_text",
    "rank_pairs",
    "scan_text",
    "screen_pairs",
]
