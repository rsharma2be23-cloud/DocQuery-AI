"""Resolve OSV aliases and check current stable releases. Send only public pin data."""

import json, re
from pathlib import Path
from urllib.request import Request, urlopen
from evaluation.repro import save, digest
from . import REPORT


def fetch(url, body=None):
    req = Request(
        url,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def main():
    pins = dict(
        re.findall(
            r"^([\w.-]+)==([^\s]+)", Path("requirements-api.txt").read_text(), re.M
        )
    )
    assert len(pins) > 100
    url = "https://api.osv.dev/v1/"
    results = fetch(
        url + "querybatch",
        {
            "queries": [
                {"package": {"name": k, "ecosystem": "PyPI"}, "version": v}
                for k, v in pins.items()
            ]
        },
    )["results"]
    report = dict(total=len(pins), pins_sha256=digest(pins), affected={})
    for key, result in zip(pins, results, strict=True):
        if not result.get("vulns"):
            continue
        assert not result.get("next_page_token")
        latest = fetch(f"https://pypi.org/pypi/{key}/json")["info"]["version"]
        print(key, pins[key], latest, flush=True)
        advisories = {}
        for row in result["vulns"]:
            id = row["id"]
            a = fetch(url + "vulns/" + id)
            advisories[id] = dict(
                aliases=a.get("aliases", []),
                modified=a["modified"],
                summary=a.get("summary"),
                url="https://osv.dev/vulnerability/" + id,
                fixed=sorted(
                    {
                        e["fixed"]
                        for item in a["affected"]
                        if item["package"]["name"].lower() == key
                        for r in item["ranges"]
                        for e in r["events"]
                        if "fixed" in e
                    }
                ),
            )
        report["affected"][key] = dict(
            version=pins[key], latest=latest, advisories=advisories
        )
    save(REPORT / "audit.json", report)


if __name__ == "__main__":
    main()
