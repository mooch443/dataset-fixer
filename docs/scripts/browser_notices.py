"""Publish the browser runtime's notices and matching library sources."""
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile


RECIPES = "pyodide-recipes-314-20260911"
LICENSE = re.compile(r"(?:licen[cs]e|copying|notice)(?:[-.].*)?", re.I)


def sources(docs, output):
    """Keep these pins in sync with Pyodide and its prebuilt package recipes."""
    raw = "https://raw.githubusercontent.com"
    yield (output / "PYODIDE-LICENSE.txt", f"{raw}/pyodide/pyodide/{output.name}/LICENSE",
           "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5")
    yield (output / "CPYTHON-LICENSE.txt", f"{raw}/python/cpython/v3.14.2/LICENSE",
           "b0e25a78cffb43f4d92de8b61ccfa1f1f98ecbc22330b54b5251e7b6ba010231")
    yield (output / "EMSCRIPTEN-LICENSE.txt", f"{raw}/emscripten-core/emscripten/5.0.3/LICENSE",
           "620a78084fc7ca97c0b5dea9abf891f3ffcadfdbf305276f099c9c4e12fc1d86")
    yield (output / "OPENBLAS-LICENSE.txt", f"{raw}/OpenMathLib/OpenBLAS/v0.3.31/LICENSE",
           "190b5a9c8d9723fe958ad33916bd7346d96fab3c5ea90832bb02d854f620fcff")
    yield (output / "geos-3.12.1.tar.bz2", "https://download.osgeo.org/geos/geos-3.12.1.tar.bz2",
           "d6ea7e492224b51193e8244fe3ec17c4d44d0777f3c32ca4fb171140549a0d03")
    yield (output / "shapely-2.1.2.tar.gz", "https://files.pythonhosted.org/packages/source/s/shapely/shapely-2.1.2.tar.gz",
           "2ed4ecb28320a433db18a5bf029986aa8afcfd740745e78847e330d5d94922a9")
    yield (output / "FFmpeg-n4.4.1.tar.gz", "https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/refs/tags/n4.4.1",
           "82b43cc67296bcd01a59ae6b327cdb50121d3a9e35f41a30de1edd71bb4a6666")
    yield (output / "opencv-python-4.11.0.86.tar.gz",
           "https://files.pythonhosted.org/packages/17/06/68c27a523103dad5837dc5b87e71285280c4f098c60e4fe8a8db6486ab09/opencv-python-4.11.0.86.tar.gz",
           "03d60ccae62304860d232272e4a4fda93c39d595780cb40b161b310244b736a4")
    yield (docs / ".generated" / f"{RECIPES}.tar.gz",
           "https://codeload.github.com/pyodide/pyodide-recipes/tar.gz/refs/tags/314-20260911",
           "caf4a2752d74abae09adafb8dfaa9730b8f850885c78d23650be1b4d24f8e925")


def build_recipes(docs, output):
    # Include the upstream build scripts and patches without unrelated test data.
    recipe = re.compile(r"packages/(libgeos|shapely|libffmpeg|opencv-python)/(meta\.yaml|extras/.+|patches/.+)")
    with tarfile.open(docs / ".generated" / f"{RECIPES}.tar.gz") as source, \
            ZipFile(output / f"{RECIPES}.zip", "w", compression=ZIP_DEFLATED) as archive:
        for item in source:
            path = item.name.removeprefix(f"{RECIPES}/")
            if item.isfile() and (path == "LICENSE" or recipe.fullmatch(path)):
                archive.writestr(path, source.extractfile(item).read())


def javascript_licenses(docs):
    # pnpm keeps a real directory per installed package and links its dependencies.
    store = docs / "node_modules/.pnpm"
    required = set(json.loads((docs / "package.json").read_text())["dependencies"])
    required.update(("@fontsource-variable/geist", "@fontsource-variable/geist-mono", "pagefind"))
    for package in sorted([*store.glob("*/node_modules/*/package.json"),
                           *store.glob("*/node_modules/@*/*/package.json")]):
        root = package.parent
        if root.is_symlink():
            continue
        meta = json.loads(package.read_text())
        files = [*root.iterdir(), *root.glob("LICENSE/*")]
        for path in sorted(files):
            if path.is_file() and LICENSE.fullmatch(path.name):
                required.discard(meta["name"])
                yield f"{meta['name']} {meta['version']}", path.read_text(encoding="utf-8")
    if required:
        raise ValueError(f"Missing site license files for {sorted(required)}")


def write(docs, output, wheels):
    build_recipes(docs, output)
    base = f"/python/{output.name}"
    notices = [f"""Third-party software in the documentation and interactive examples

These components retain their own licenses. The JavaScript and font list includes
build dependencies. The SAWIT photos and labels are credited at /data/SAWIT-LICENSE.txt.

Pyodide {output.name} and its build recipes use the Mozilla Public License 2.0.
Obtain their source at https://github.com/pyodide/pyodide/tree/{output.name}
and https://github.com/pyodide/pyodide-recipes/tree/314-20260911.
Pyodide includes CPython 3.14.2 built with Emscripten 5.0.3.
SciPy includes OpenBLAS 0.3.31. Each Python wheel includes its own notices.

Shapely uses GEOS and OpenCV includes FFmpeg. GEOS and FFmpeg are covered
by the GNU Lesser General Public License 2.1. You may modify and relink them
and reverse engineer the combined software to debug those modifications.
Download the matching sources and Pyodide build scripts from this site.

{base}/geos-3.12.1.tar.bz2
{base}/shapely-2.1.2.tar.gz
{base}/FFmpeg-n4.4.1.tar.gz
{base}/opencv-python-4.11.0.86.tar.gz
{base}/{RECIPES}.zip"""]
    for path in sorted(output.glob("*-LICENSE.txt")):
        notices.extend((path.name, path.read_text(encoding="utf-8")))
    with tarfile.open(output / "geos-3.12.1.tar.bz2") as source:
        notices.extend(("GEOS and FFmpeg", source.extractfile("geos-3.12.1/COPYING").read().decode()))
    for name in sorted(wheels):
        with ZipFile(output / name) as archive:
            texts = {archive.read(path).decode() for path in archive.namelist()
                     if LICENSE.fullmatch(Path(path).name)}
            if not texts:
                raise ValueError(f"Missing browser license for {name}")
            notices.extend((name, *sorted(texts)))
    # Identical notices (for example Vega modules) only need one copy.
    grouped = {}
    for package, text in javascript_licenses(docs):
        grouped.setdefault(text, set()).add(package)
    for text, packages in grouped.items():
        notices.extend((", ".join(sorted(packages)), text))
    (output.parent / "THIRD-PARTY.txt").write_text("\n\n".join(notices) + "\n", encoding="utf-8")
