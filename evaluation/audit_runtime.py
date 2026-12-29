"""Query OSV for the public package names and versions in the API lock."""

import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from evaluation.repro import save


def main():
    lock = Path("requirements-api.txt")
    pairs = re.findall(
        r"^([A-Za-z0-9_.-]+)==([^\s;]+)", lock.read_text(encoding="utf8"), re.M
    )
    request = Request(
        "https://api.osv.dev/v1/querybatch",
        headers={"Content-Type": "application/json"},
        data=json.dumps(
            {
                "queries": [
                    dict(package=dict(name=name, ecosystem="PyPI"), version=version)
                    for name, version in pairs
                ]
            }
        ).encode(),
    )
    with urlopen(request, timeout=25) as response:
        results = json.load(response)["results"]
    affected = [
        dict(
            package=name,
            version=version,
            advisories=[item["id"] for item in match["vulns"]],
        )
        for (name, version), match in zip(pairs, results, strict=True)
        if match.get("vulns")
    ]
    report = dict(source="OSV PyPI querybatch", packages=len(pairs), affected=affected)
    save(Path(".phase1") / "api-runtime-audit.json", report)
    print(report)


if __name__ == "__main__":
    main()
