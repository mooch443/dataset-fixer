"""Verify the machine-readable views against their pages and executable downloads."""
from functools import cache
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from check_links import HOST, OUTPUT, Page

DOCS = Path(__file__).resolve().parents[1]
CONTENT = DOCS / "src/content/docs"
BASE = f"https://{HOST}/"


@cache
def html(path):
    parsed = Page()
    parsed.feed(path.read_text(encoding="utf-8"))
    parsed.close()
    return parsed


def check_links(path, text):
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        target = urlsplit(link)
        if not target.hostname:
            raise ValueError(f"{path}: expected an absolute link, found {link}")
        if target.hostname != HOST:
            continue
        file = OUTPUT / target.path.lstrip("/")
        if file.is_dir():
            file /= "index.html"
        if not file.is_file() or (target.fragment and target.fragment not in html(file).anchors):
            raise ValueError(f"{path}: missing target {link}")


def main():
    index = (OUTPUT / "llms.txt").read_text(encoding="utf-8")
    full = (OUTPUT / "llms-full.txt").read_text(encoding="utf-8")
    ref = json.loads((DOCS / ".generated/release.json").read_text())["ref"]
    if not index.startswith(f"# dataset-fixer\n\n> {ref} ") or f"{BASE}llms-full.txt" not in index:
        raise ValueError("Missing or stale llms.txt introduction")
    check_links("llms.txt", index)
    check_links("llms-full.txt", full)
    seen = set()
    for source in CONTENT.rglob("*.md*"):
        route = source.relative_to(CONTENT).with_suffix("")
        if route.name == "index":
            route = route.parent
        name = (route / "index.md").as_posix()
        seen.add(name)
        page = (OUTPUT / name).read_text(encoding="utf-8")
        original = source.read_text(encoding="utf-8")
        if index.count(f"]({BASE}{name})") != 1 or page.partition("\n\n")[0] not in full:
            raise ValueError(f"{name}: missing page from agent documentation")
        if not page.startswith("# ") or f"[dataset-fixer {ref}]" not in page or re.search(
            r"(?m)^\s*(?:</?[A-Z]|import .* from )", page
        ):
            raise ValueError(f"{name}: stale release or unexpanded component")
        check_links(name, page)
        # Match both the signature and the public import from the generated API.
        for code in re.findall(r"```python[^\n]*\n(.*?)```", original, re.S):
            if code not in page or code not in full:
                raise ValueError(f"{name}: missing or changed Python block")
        links = html(OUTPUT / route / "index.html").links
        if not {"/llms.txt", f"/{name}"} <= links:
            raise ValueError(f"{name}: HTML does not advertise its Markdown page and index")
        for link in links:
            if link.startswith("/examples/"):
                script = (OUTPUT / link[1:]).read_text(encoding="utf-8")
                if f"{BASE}{link[1:]}" not in page or script not in page or script not in full:
                    raise ValueError(f"{name}: missing or stale script {link}")
    if seen != {p.relative_to(OUTPUT).as_posix() for p in OUTPUT.rglob("index.md")}:
        raise ValueError("Markdown pages differ from the source inventory")
    print(f"Verified the agent index, combined reference and {len(seen)} individual Markdown pages.")


if __name__ == "__main__":
    main()
