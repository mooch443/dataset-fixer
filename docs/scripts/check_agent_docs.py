"""Verify the machine-readable views against their pages and executable downloads."""
from functools import cache
from pathlib import Path
import re
from urllib.parse import urlsplit
from zipfile import ZipFile

from check_links import HOST, OUTPUT, Page
from prepare import SRC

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


def check_license(index):
    # Historical builds use the license from the framework revision under test.
    public = OUTPUT / "python"
    terms = SRC.parent / "ADDITIONAL-TERMS.txt"
    if terms.is_file() != (public / terms.name).exists():
        raise ValueError("Section 7 terms differ from the selected release")
    with ZipFile(public / "dataset-fixer.zip") as archive:
        for path in (SRC.parent / "LICENSE", terms):
            member = f"dataset_fixer/{path.name}"
            if not path.exists():
                if member in archive.namelist():
                    raise ValueError(f"Unexpected {member} in the browser archive")
                continue
            name = path.with_suffix(".txt").name
            if not (path.read_bytes() == (public / name).read_bytes() == archive.read(member)):
                raise ValueError(f"Stale {name} in the site or browser archive")
            if f"{BASE}python/{name}" not in index:
                raise ValueError(f"Missing {name} in the documentation index")


def main():
    index = (OUTPUT / "llms.txt").read_text(encoding="utf-8")
    full = (OUTPUT / "llms-full.txt").read_text(encoding="utf-8")
    if not index.startswith("# dataset-fixer\n\n> ") or f"{BASE}llms-full.txt" not in index:
        raise ValueError("Missing or stale llms.txt introduction")
    install = "pip install git+https://github.com/mooch443/dataset-fixer.git"
    if f"`{install}`" not in index or f"{install}\n" not in full or "dataset-fixer.git@" in full:
        raise ValueError("Use the unpinned GitHub installation command in agent documentation")
    check_links("llms.txt", index)
    check_links("llms-full.txt", full)
    check_license(index)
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
        if not page.startswith("# ") or "[dataset-fixer](" not in page or re.search(
            r"(?m)^\s*(?:</?[A-Z]|import .* from )", page
        ):
            raise ValueError(f"{name}: missing page link or unexpanded component")
        check_links(name, page)
        # Keep public imports and type aliases intact in both Markdown views.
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
