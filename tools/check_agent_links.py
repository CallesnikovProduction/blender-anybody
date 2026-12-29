#!/usr/bin/env python3
"""Offline check of the repo's Markdown navigation (no packages or network)."""
import argparse
from collections import defaultdict
from functools import lru_cache
import html
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

MAP = Path("multi-agent-arch/human-to-3d-start.md")
RUN = MAP.with_name("human-to-3d-model-run.md")
ART = MAP.parent / "roles/02-art-director.md"
HANDOFF = MAP.parent / "templates/01-handoff.md"
REQUIRED = {RUN, HANDOFF} | {
    MAP.parent / folder / (name + ".md")
    for folder, names in [
        ("roles", "01-coordinator 02-art-director 03-anatomy 04-surface 05-groom 06-lighting 07-reviewer"),
        ("protocols", "01-references 02-workflow 03-quality-gates"),
    ] for name in names.split()
}


def prose(path):
    fence = None
    for num, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        m = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence:
            if m and m[1][0] == fence[0] and len(m[1]) >= len(fence) and not m[2].strip():
                fence = None
        elif m:
            fence = m[1]
        elif not line.startswith(("    ", "\t")):
            yield num, line


def targets(line):
    # Mask inline code but retain offsets; parse balanced parentheses in URLs.
    masked = re.sub(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", lambda m: " " * len(m[0]), line)
    for start in re.finditer(r"(?<!\\)\]\(", masked):
        if "[" not in masked[:start.start()]:
            continue
        i = start.end()
        depth = 1
        while i < len(masked) and depth:
            if masked[i] == "\\":
                i += 2
                continue
            depth += (masked[i] == "(") - (masked[i] == ")")
            i += 1
        if not depth:
            raw = line[start.end():i-1].strip()
            if raw.startswith("<") and ">" in raw:
                raw = raw[1:raw.index(">")]
            else:
                raw = re.sub(r"""\s+(?:"[^"]*"|'[^']*'|\([^()]*\))$""", "", raw)
            yield html.unescape(re.sub(r"\\([() ])", r"\1", raw))


@lru_cache(maxsize=None)
def anchors(path):
    seen = set()
    for _, line in prose(path):
        seen.update(re.findall(r'<(?:a|span)\b[^>]*?\b(?:id|name)=["\']([^"\']+)["\']', line, re.I))
        m = re.match(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if m:
            title = re.sub(r"\[([^]]+)\]\([^)]*\)|<[^>]+>", lambda g: g[1] or "", m[1])
            slug = re.sub(r"[^\w\- ]", "", html.unescape(title).casefold()).replace(" ", "-")
            adjusted, n = slug, 0
            while adjusted in seen:
                n += 1
                adjusted = f"{slug}-{n}"
            seen.add(adjusted)
    return seen


def check(root):
    graph = defaultdict(set)
    links = failures = graph_errors = 0
    docs = [Path("README.md"), *(p.relative_to(root) for p in sorted((root / MAP.parent).rglob("*.md")))]
    for src in docs:
        if not (root / src).is_file():
            print(f"{src}:1: missing document")
            failures += 1
            continue
        for line, content in prose(root / src):
            for dest in targets(content):
                u = urlsplit(dest)
                if u.scheme or u.netloc or dest.startswith("//"):
                    continue
                links += 1
                part = unquote(u.path)
                base = root if part.startswith("/") else (root / src.parent)
                path = (base / part.lstrip("/") if part else root / src).resolve()
                if not path.is_relative_to(root) or not path.exists():
                    issue = "missing or outside repository"
                elif u.fragment and path.suffix.lower() == ".md" and unquote(u.fragment) not in anchors(path):
                    issue = "missing anchor"
                else:
                    graph[src].add(path.relative_to(root))
                    continue
                print(f"{src}:{line}: {issue}: {dest}")
                failures += 1
    reached, stack = set(), [MAP]
    while stack:
        node = stack.pop()
        if node not in reached:
            reached.add(node)
            stack.extend(graph[node] - reached)
    for dst in sorted(REQUIRED - reached):
        print(f"{MAP}:1: unreachable from map: {dst}")
        graph_errors += 1
    walk = [RUN, MAP, ART, HANDOFF, MAP]
    for src, dst in zip(walk, walk[1:]):
        if dst not in graph[src]:
            print(f"{src}:1: required direct handoff missing: {dst}")
            graph_errors += 1
    print(f"Documents: {len(docs)}; local links: {links}; broken links: {failures}; "
          f"map targets: {len(REQUIRED & reached)}/{len(REQUIRED)}; route errors: {graph_errors}")
    return int(bool(failures or graph_errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    raise SystemExit(check(cli.parse_args().root.resolve()))
