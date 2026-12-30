"""Check paired model decisions for each group and true class."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from quietbias.decisions import DecisionChange, compare_by_class, compare_decisions

Label = str | int


@dataclass(frozen=True)
class GroupChange:
    group: str = field(repr=False)
    change: DecisionChange
    classes: dict[Label, DecisionChange] = field(repr=False)


@dataclass(frozen=True)
class GroupReport:
    overall: DecisionChange
    classes: dict[Label, DecisionChange] = field(repr=False)
    groups: tuple[GroupChange, ...]

    def to_json(self, *, include_names: bool = False) -> str:
        """Preserve first occurrence order and omit names by default."""
        result = asdict(self.overall)
        result["observed_classes"] = len(self.classes)
        indices = {label: i for i, label in enumerate(self.classes)}

        def details(values: dict[Label, DecisionChange]) -> list[dict]:
            rows = []
            for label, change in values.items():
                counts = asdict(change)
                counts["class_index"] = indices[label]
                if include_names:
                    counts["label"] = label if isinstance(label, str) else int(label)
                rows.append(counts)
            return rows

        result["classes"] = details(self.classes)
        result["groups"] = []
        for group in self.groups:
            entry = asdict(group.change)
            if include_names:
                entry["group"] = group.group
            entry["classes"] = details(group.classes)
            entry["missing_classes"] = len(self.classes) - len(group.classes)
            result["groups"].append(entry)
        return json.dumps(result, indent=2, allow_nan=False) + "\n"

    def exit_code(
        self,
        *,
        minimum: int = 1,
        minimum_per_class: int = 1,
        max_error_increase: float | None = None,
        max_class_increase: float | None = None,
        max_broken: float | None = None,
    ) -> int:
        """Apply overall limits globally and within each group. Check support first."""
        if any(
            type(n) is not int or n < 1 for n in (minimum, minimum_per_class)
        ) or any(
            v is not None and (type(v) not in (float, int) or not 0 <= v <= 1)
            for v in (max_error_increase, max_class_increase, max_broken)
        ):
            raise ValueError("Use positive minimum counts and limits in [0, 1]")
        if any(
            g.change.n < minimum
            or len(g.classes) != len(self.classes)
            or any(c.n < minimum_per_class for c in g.classes.values())
            for g in self.groups
        ):
            return 2
        for change, classes in [
            (self.overall, self.classes),
            *((g.change, g.classes) for g in self.groups),
        ]:
            if (
                (max_broken is not None and change.broken / change.n > max_broken)
                or (
                    max_error_increase is not None
                    and change.error_change > max_error_increase
                )
                or (
                    max_class_increase is not None
                    and any(
                        c.error_change > max_class_increase for c in classes.values()
                    )
                )
            ):
                return 1
        return 0


def compare_groups(
    truth: Sequence[Label],
    before: Sequence[Label],
    after: Sequence[Label],
    groups: Sequence[str],
) -> GroupReport:
    """Compare aligned predictions for a fixed partition, never ranking on test errors."""
    if isinstance(groups, (str, bytes)) or len(groups) != len(truth):
        raise ValueError("Supply one group name per row")
    overall = compare_decisions(truth, before, after)
    classes = compare_by_class(truth, before, after)
    indices: dict[str, list[int]] = {}
    for i, name in enumerate(groups):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every row needs a nonblank string group")
        indices.setdefault(name, []).append(i)
    changes = []
    for name, ids in indices.items():
        values = tuple([seq[i] for i in ids] for seq in (truth, before, after))
        changes.append(
            GroupChange(name, compare_decisions(*values), compare_by_class(*values))
        )
    return GroupReport(overall, classes, tuple(changes))
