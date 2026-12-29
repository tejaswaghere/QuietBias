"""Find a planted error concentration using only example prediction logs."""

from quietbias import Example, discover_errors


def tickets(prefix: str) -> list[Example]:
    rows = []
    for channel in ("email", "phone"):
        for region in ("north", "south"):
            for i in range(25):
                text = f"{channel} {prefix}{i}x{len(rows)} {region}"
                fails = channel == "email" and region == "south"
                rows.append(Example(text, "support", "billing" if fails else "support"))
    return rows


if __name__ == "__main__":
    dev, test = tickets("dev"), tickets("test")
    report = discover_errors(dev, test)
    for finding in report.findings:
        print(finding.cues, finding.verification.cells, finding.holm)
        if len(finding.cues) == 2:
            failures = [
                row
                for row in test
                if finding.matches(row.text) and row.prediction != row.label
            ]
            print(f"{len(failures)} failed tickets in this pair")
