"""Check internal pages, fragments and asset references in the static build without a server."""
from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urljoin, urlsplit


HOST = "fixer.potoo.dev"
OUTPUT = Path(__file__).resolve().parents[2] / "build" / HOST


def css_links(css):
    for match in re.finditer(r"""(?:url\(\s*|@import\s+)['"]?([^'")\s]+)""", css, re.I):
        if not match[1].startswith("#"):
            yield match[1]


class Page(HTMLParser):
    def __init__(self, name=""):
        super().__init__()
        self.name = name
        self.anchors = set()
        self.links = set()
        self.images = set()
        self.base = ""
        self.in_style = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img" and attrs.get("src"):
            self.images.add(attrs["src"])
        if attrs.get("id"):
            self.anchors.add(attrs["id"])
        # Astro emits the error document as 404.html, but its own metadata uses /404/.
        # Keep checking actual links, including links inside the error document.
        if self.name == "404.html":
            canonical = f"https://{HOST}/404/"
            if tag == "link" and attrs.get("rel") == "canonical" and attrs.get("href") == canonical:
                return
            if tag == "meta" and attrs.get("property") == "og:url" and attrs.get("content") == canonical:
                return
        if tag == "a" and attrs.get("name"):
            self.anchors.add(attrs["name"])
        if tag == "base":
            self.base = attrs.get("href", "")
            return
        if tag == "style":
            self.in_style = True
        if attrs.get("style"):
            self.links.update(css_links(attrs["style"]))
        for attr in ("href", "xlink:href", "src", "poster", "action", "formaction"):
            if attrs.get(attr):
                self.links.add(attrs[attr])
        for attr in ("srcset", "imagesrcset"):
            # A data URI may contain commas. A descriptor ends at the next comma.
            for url in re.findall(r"(?:^|,)\s*([^\s,]+(?:,[^\s,]+)*)[^,]*", attrs.get(attr) or ""):
                self.links.add(url)
        if tag == "object" and attrs.get("data"):
            self.links.add(attrs["data"])
        if tag == "meta" and attrs.get("content"):
            if (attrs.get("property") or attrs.get("name")) in {"og:image", "twitter:image", "og:url"}:
                self.links.add(attrs["content"])
            if (attrs.get("http-equiv") or "").lower() == "refresh":
                match = re.search(r"""url\s*=\s*['"]?([^'"]+)""", attrs["content"], re.I)
                if match:
                    self.links.add(match[1])

    def handle_endtag(self, tag):
        if tag == "style":
            self.in_style = False

    def handle_data(self, data):
        if self.in_style:
            self.links.update(css_links(data))


def check(root):
    # Use exact path spelling even on case-insensitive development filesystems.
    files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if "index.html" not in files:
        raise SystemExit(f"No built index.html in {root}")
    pages = {}
    for name in sorted(files):
        if name.endswith(".html"):
            page = Page(name)
            page.feed((root / name).read_text(encoding="utf-8"))
            page.close()
            pages[name] = page
        elif name.endswith(".css"):
            sheet = Page()
            sheet.links.update(css_links((root / name).read_text(encoding="utf-8")))
            pages[name] = sheet
    broken = []
    checked = 0
    for name, page in pages.items():
        base = urljoin(f"https://{HOST}/{name}", page.base)
        for link in sorted(page.links):
            target = urlsplit(urljoin(base, link.strip()))
            if target.scheme not in {"https", "http"} or target.hostname != HOST:
                continue
            checked += 1
            path = unquote(target.path).lstrip("/")
            if path not in files:
                path = (path.rstrip("/") + "/index.html").lstrip("/")
            anchor = unquote(target.fragment).partition(":~:text=")[0]
            if path not in files:
                broken.append(f"{name} → {link} (missing file)")
            elif path.endswith(".html") and anchor and anchor not in pages[path].anchors:
                broken.append(f"{name} → {link} (missing anchor)")
    if broken:
        raise SystemExit("\n".join(broken) + f"\n{len(broken)} broken local references.")
    print(f"Verified {checked} local references across {len(pages)} HTML and CSS files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=OUTPUT)
    check(parser.parse_args().root)
