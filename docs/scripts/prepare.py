"""Prepare the matching Python source, release metadata and verified browser wheels."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from . import browser_notices
else:
    import browser_notices

DOCS = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("DATASET_FIXER_SRC", DOCS.parent / "src")).resolve()
RUNTIME = "314.0.8"
OUTPUT = DOCS / "public/python" / RUNTIME
CORE = {
    "pyodide.mjs": "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70",
    "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
    "pyodide.asm.mjs": "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972",
    "python_stdlib.zip": "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28",
    "pyodide.asm.wasm": "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329",
}
PACKAGES = ["numpy", "pandas", "pillow", "pyyaml", "tqdm", "shapely", "opencv-python", "altair", "scipy"]


def fetch(path, url, expected):
    if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
        return
    with urlopen(url, timeout=90) as response:
        data = response.read()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Bad checksum for {path.name}. Refusing to bundle this file.")
    path.write_bytes(data)


def fetch_runtime(item):
    name, expected = item
    fetch(OUTPUT / name, f"https://cdn.jsdelivr.net/pyodide/v{RUNTIME}/full/{name}", expected)


def runtime():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch_runtime, CORE.items()))
        index = json.loads((OUTPUT / "pyodide-lock.json").read_text())["packages"]
        needed = list(PACKAGES)
        wheels = {}
        while needed:
            pkg = index[needed.pop().lower().replace("_", "-")]
            if pkg["file_name"] not in wheels:
                wheels[pkg["file_name"]] = pkg["sha256"]
                needed.extend(pkg["depends"])
        list(pool.map(fetch_runtime, wheels.items()))
        sources = [pool.submit(fetch, path, url, digest)
                   for path, url, digest in browser_notices.sources(DOCS, OUTPUT)]
        for source in sources:
            source.result()
    browser_notices.write(DOCS, OUTPUT, wheels)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=SRC, text=True).strip()


def source_revision():
    # Prepare a release before its tag exists. Read the framework checkout's
    # quickstart so historical builds use their own release, too.
    readme = (SRC.parent / "README.md").read_text(encoding="utf-8")
    target = re.search(r"^pip install git\+https://github\.com/mooch443/dataset-fixer\.git@(v\d+(?:\.\d+)+)$",
                       readme, re.MULTILINE)
    if target and not git("tag", "--list", target[1]):
        return target[1], target[1]

    # Once tagged, link to the exact commit behind the release.
    revision = git("rev-parse", "HEAD")
    release = git("describe", "--tags", "--match", "v[0-9]*", "--abbrev=0", "--always")
    ref = revision
    if release.startswith("v") and not git("diff", "--name-only", release, revision, "--", ".",
                                           "../pyproject.toml", "../LICENSE", "../ADDITIONAL-TERMS.txt"):
        ref = release
    return ref, git("rev-parse", ref + "^{commit}")


def prepare():
    ref, revision = source_revision()
    terms = SRC.parent / "ADDITIONAL-TERMS.txt"
    meta = dict(revision=revision, ref=ref, runtime=RUNTIME, packages=PACKAGES, hasAdditionalTerms=terms.is_file())
    (DOCS / ".generated").mkdir(exist_ok=True)
    (DOCS / ".generated/release.json").write_text(json.dumps(meta))
    runtime()
    with ZipFile(OUTPUT.parent / "dataset-fixer.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted((SRC / "dataset_fixer").rglob("*.py")):
            if path.name != "_version.py" and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(SRC))
        archive.writestr("dataset_fixer/_version.py", f"__version__ = {ref.removeprefix('v')!r}\n")
        archive.write(SRC.parent / "LICENSE", "dataset_fixer/LICENSE")
        (OUTPUT.parent / "LICENSE.txt").write_bytes((SRC.parent / "LICENSE").read_bytes())
        public_terms = OUTPUT.parent / terms.name
        if terms.is_file():
            archive.write(terms, f"dataset_fixer/{terms.name}")
            public_terms.write_bytes(terms.read_bytes())
        else:
            # A historical build may reuse a newer release's output directory.
            public_terms.unlink(missing_ok=True)
    print(f"Bundled {ref} with Pyodide {RUNTIME}")


if __name__ == "__main__":
    prepare()
