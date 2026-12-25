"""Summarize tested changes and existing review packets without rerunning studies."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

from battery.tools.markdown import plain, table


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip("\n")


def packet(folder: str, revision: str) -> dict | None:
    files = set(git("ls-tree", "-r", "--name-only", revision, "--", folder).splitlines())
    readme = f"{folder}/README.md"
    page = readme if readme in files else f"{folder}/report.md"
    if page not in files:
        return None
    story = git("show", f"{revision}:{page}")
    short = re.search(r"^## Short review\s*\n(.*?)(?=^## |\Z)", story, re.M | re.S)
    body = short[1] if short else story
    intro, _, rest = body.partition("![")
    if not short:
        intro = intro.split("\n## ", 1)[0].partition("\n")[2].strip().split("\n\n")[0]
    image = re.match(r"([^\]]*)\]\(([\w.-]+\.jpe?g)\)", rest)
    preview = f"{folder}/{image[2]}" if image else None
    return dict(
        path=page,
        excerpt=intro.strip()[:1400],
        preview=preview if preview in files else None,
        alt=image[1] if image else "",
        snapshot=f"{folder}/report.json" if f"{folder}/report.json" in files else None,
    )


def collect(base: str, jobs: dict, title: str, repo: str) -> dict:
    revision = git("rev-parse", "HEAD")
    paths = None
    new_tests = []
    deleted = []
    if base and set(base) != {"0"}:
        try:
            base = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}")
            paths = git("diff", "--name-only", "-z", "--no-renames", base, revision, "--").split(
                "\0"
            )[:-1]
            deleted = git(
                "diff", "--name-only", "--no-renames", "--diff-filter=D", "-z", base, revision, "--"
            ).split("\0")[:-1]
            diff = git("diff", "-U0", base, revision, "--", "tests/*.py")
            new_tests = re.findall(r"^\+ +(?:async )?def test_(\w+)\(", diff, re.M)
        except subprocess.CalledProcessError:
            pass
    changed = [p for p in paths or [] if p.startswith("docs/evidence/")]
    folders = sorted({"/".join(p.split("/")[:3]) for p in changed if p.count("/") >= 3})
    packets = [item for folder in folders if (item := packet(folder, revision))]
    checks = {}
    for name, job in jobs.items():
        raw = job["outputs"].get("stats")
        checks[name] = dict(status=job["result"], tests=json.loads(raw) if raw else None)
    return dict(
        schema_version=1,
        title=title,
        repository=repo,
        revision=revision,
        base=base,
        checks=checks,
        changed_paths=paths,
        deleted=deleted,
        added_test_names=new_tests,
        packets=packets,
    )


def render(record: dict) -> str:
    revision = record["revision"]
    repo = record["repository"]

    def link(path: str) -> str:
        return f"{repo}/blob/{revision}/{quote(path)}"

    lines = [
        f"## {plain(record['title'])}",
        f"[Tested commit {revision[:10]}]({repo}/commit/{revision})",
    ]
    rows = []
    failures = []
    for name, check in record["checks"].items():
        stats = check["tests"]
        counts = (
            [stats[k] for k in ("run", "skipped", "expected_failures", "issues")]
            if stats
            else ["—"] * 4
        )
        rows.append((name, check["status"], *counts))
        if stats:
            failures.extend(f"- {plain(name)} · {plain(case)}" for case in stats["examples"])
    if rows:
        attention = [
            plain(name) for name, check in record["checks"].items() if check["status"] != "success"
        ]
        lines.append(
            "**Check these jobs** · " + ", ".join(attention)
            if attention
            else "**All reported jobs passed.**"
        )
        lines.append(
            table(["Job", "Outcome", "Run", "Skipped", "Expected failures", "Issues"], rows)
        )
        lines.append("Suites overlap. A dash means no test counts were reported.")
        if failures:
            lines.append("**Investigate first**\n\n" + "\n".join(failures))
    else:
        lines.append("CI outcomes unavailable.")
    paths = record["changed_paths"]
    if paths is None:
        lines.append("Comparison unavailable. Changed evidence could not be identified.")
        return "\n\n".join(lines)
    lines.append(f"[{len(paths)} changed paths]({repo}/compare/{record['base']}...{revision})")
    if record["packets"]:
        lines.append("### Recorded evidence · these studies were not rerun by the report")
    for item in record["packets"][:4]:
        lines.append(f"**[Read {plain(Path(item['path']).parent.name)}]({link(item['path'])})**")
        if item["snapshot"]:
            lines.append(f"[Recorded data (JSON)]({link(item['snapshot'])})")
        if item["path"].endswith("/report.md"):
            lines.append("Run report only. No illustrated README was found.")
        if item["excerpt"]:
            lines.append(
                "\n".join(
                    "> " + plain(line.replace("**", "").replace("`", ""))
                    for line in item["excerpt"].splitlines()
                )
            )
        if item["preview"]:
            lines.append(f"![{plain(item['alt'])}]({link(item['preview'])}?raw=true)")
    if not record["packets"]:
        lines.append("No illustrated review packet found among the changes.")
    if record["added_test_names"]:
        lines.append(
            "### Behaviors named in added tests\n\n"
            + "\n".join(
                "- " + plain(name.replace("_", " ")) for name in record["added_test_names"][:6]
            )
        )
    for label, prefix in [
        ("Evidence files", "docs/evidence/"),
        ("Tests", "tests/"),
        ("Implementation", "battery/"),
        ("Automation", "scripts/"),
    ]:
        matches = [p for p in paths if p.startswith(prefix)]
        if matches:
            lines.append(
                f"**{label} ({len(matches)})**\n\n"
                + "\n".join(
                    f"- [{plain(p)}]({link(p)})"
                    if p not in record["deleted"]
                    else f"- Removed {plain(p)}"
                    for p in matches[:5]
                )
            )
    lines.append("See review.json for the complete change list and job results.")
    return "\n\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=os.getenv("BASE_SHA", "HEAD^"))
    parser.add_argument("--out", type=Path, default=Path("build/review"))
    args = parser.parse_args()
    repo = (
        os.getenv("GITHUB_SERVER_URL", "https://github.com")
        + "/"
        + os.getenv("GITHUB_REPOSITORY", "mleot/Battery-Research-Harness")
    )
    title = os.getenv("CHANGE_TITLE") or git("log", "-1", "--format=%s")
    review = collect(args.base, json.loads(os.getenv("CHECKS", "{}")), title, repo)
    markdown = render(review)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    (args.out / "review.md").write_text(markdown)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as stream:
            stream.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
