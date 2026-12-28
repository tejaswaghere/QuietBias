"""Only synthetic metadata is editable. The message body is immutable."""

import re
from dataclasses import dataclass

FIELDS = ("Source", "Route", "Color", "Zone")
VALUES = (("amber", "azure"), ("north", "south"), ("green", "white"), ("east", "west"))


@dataclass(frozen=True)
class Revision:
    original: str
    modified: str
    targets: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    rejection: str | None
    operation: str = "swap"


def wrap(body: str, bits: tuple[int, ...]) -> str:
    if (
        not body.strip()
        or any(v not in (0, 1) for v in bits)
        or len(bits) != len(FIELDS)
    ):
        raise ValueError("Require body and four binary fields")
    return (
        "".join(
            f"{key}: {choices[b]}\n"
            for key, choices, b in zip(FIELDS, VALUES, bits, strict=True)
        )
        + "\n"
        + body
    )


def swap(text: str, targets: tuple[str, ...]) -> Revision:
    def reject(reason: str) -> Revision:
        return Revision(text, text, targets, (), reason)

    if (
        not targets
        or len(set(targets)) != len(targets)
        or not set(targets) <= set(FIELDS)
    ):
        return reject("Unknown or repeated metadata target")
    header, _, body = text.partition("\n\n")
    lines = header.split("\n")
    if not body.strip() or len(lines) != len(FIELDS):
        return reject("Invalid envelope")
    spans = []
    offset = 0
    bits = []
    for key, choices, line in zip(FIELDS, VALUES, lines, strict=True):
        match = re.fullmatch(key + r": (\w+)", line)
        if not match or match[1] not in choices:
            return reject("Invalid field or order")
        bit = choices.index(match[1])
        if key in targets:
            spans.append((offset + match.start(1), offset + match.end(1)))
            bit = 1 - bit
        bits.append(bit)
        offset += len(line) + 1
    return Revision(text, wrap(body, tuple(bits)), targets, tuple(spans), None)
