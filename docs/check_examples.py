"""Require agreement between the published snippets, source capabilities and real runs."""
import argparse
import ast
from html import unescape
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from check_models import TASKS
from generate_api import CONTENT, GUIDES, SRC
from scripts.check_links import OUTPUT, Page
from previews import assemble
from usage import PLOTS, RECIPES, RESULT_EXAMPLES, USAGE, backend

DOCS = Path(__file__).resolve().parent
EXAMPLES = DOCS / "examples"


def check_matrix():
    # Keep this check independent of the test list. A newly supported task must
    # fail release verification until the examples run against that backend too.
    selection = SRC / "dataset_fixer/training/selection.py"
    tree = ast.parse(selection.read_text())
    supported, = (node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "supported" for t in node.targets))
    expected = {key.attr.lower(): ast.literal_eval(value)
                for key, value in zip(supported.keys, supported.values, strict=True)}
    expected["id"] = {"id"}
    actual = {family: set(tasks) for family, tasks in TASKS.items()}
    if expected != actual:
        raise ValueError(f"Training checks differ from the framework. Expected {expected}, found {actual}")


def check_pages():
    files = {path.relative_to(EXAMPLES).with_suffix("").as_posix() for path in EXAMPLES.rglob("*.py")}
    for name in sorted(files):
        path = EXAMPLES / (name + ".py")
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Dict) and len(node.keys) > 1:
                entries = [key or value for key, value in zip(node.keys, node.values)]
                lines = [node.lineno, *(entry.lineno for entry in entries), node.end_lineno]
                if len(set(lines)) != len(lines):
                    raise ValueError(f"{path}:{node.lineno}: put each dictionary entry on its own line")
    used = {part for _, source, setup in USAGE.values() for part in (*setup, source)}
    used.update(name for _, name in RESULT_EXAMPLES.values())
    for path in CONTENT.rglob("*.mdx"):
        if path.is_relative_to(CONTENT / "api"):
            continue
        text = path.read_text()
        if re.search(r"```(?:py|python)\b", text):
            raise ValueError(f"Use <Example> with an executable source in {path}")
        examples = re.findall(r'<Example\s+name="([^"]+)"', text)
        if not examples and path.relative_to(CONTENT).with_suffix("").as_posix() in GUIDES:
            raise ValueError(f"Include an executable example in {path}")
        for name in examples:
            used.add(name)
            used.update(RECIPES[name][1])
    if files != used:
        raise ValueError(f"Published example inventory mismatch: {sorted(files ^ used)}")
    quickstart = (EXAMPLES / "data/open.py").read_text()
    if f"```python\n{quickstart}```" not in (DOCS.parent / "README.md").read_text():
        raise ValueError("Keep the README quickstart in sync with examples/data/open.py")


def publish_figures(site, generated, outputs):
    """Match the actual rendered pages against a clean directory for this build."""
    required = set()
    seen = set()
    for path in site.rglob("*.html"):
        page = Page()
        html = path.read_text(encoding="utf-8")
        page.feed(html)
        page.close()
        for card in html.split('data-example="')[1:]:
            name = card.partition('"')[0]
            seen.add(name)
            if name in outputs:
                preview = re.search(r'<pre [^>]*(?:data-status="sample"|class="sample-text")[^>]*>(.*?)</pre>', card, re.S)
                if not preview or unescape(preview[1]) != outputs[name]:
                    raise ValueError(f"{path}: missing or stale output for {name}")
            elif name not in PLOTS:
                raise ValueError(f"{path}: no verified preview for {name}")
            if name in PLOTS and f'src="/figures/{PLOTS[name][0]}.png"' not in card.split('class="example-actions"', 1)[0]:
                raise ValueError(f"{path}: missing plot preview for {name}")
        for image in page.images:
            if image.startswith("/_astro/mark.") and image.endswith(".svg"):
                continue  # The site logo is the only non-example image.
            if not image.startswith("/figures/"):
                raise ValueError(f"{path}: generate the image {image} from an example under /figures/")
            required.add(image.removeprefix("/figures/"))
    if missing := outputs.keys() - seen:
        raise ValueError(f"Examples missing from built pages: {sorted(missing)}")
    fresh = {path.relative_to(generated).as_posix() for path in generated.rglob("*") if path.is_file()}
    if not required or fresh != required:
        raise ValueError(f"Figures not rebuilt: {sorted(required - fresh)}. Unused figures: {sorted(fresh - required)}")
    shutil.copytree(generated, site / "figures", dirs_exist_ok=True)
    print(f"Published {len(fresh)} freshly generated figures.")


def check_runs(runs):
    """Every downloadable model example must have run with its setup, in order."""
    executed = {step for steps in runs.values() for step in steps}
    required = {path.stem for path in (EXAMPLES / "models").glob("*.py")}
    if executed != required:
        raise ValueError(f"Model execution inventory mismatch: {sorted(required ^ executed)}")
    for (family, task), steps in runs.items():
        # POLO uses the native fork directly, without a TrainingResult.
        if task != "polo":
            expected = {"fine_tune"}
            if family in {"yolo", "rfdetr"}:
                expected.update({"fine_tune_files", f"preview_{family}"})
            if missing := expected.difference(steps):
                raise ValueError(f"Missing fine-tuning examples for {family}/{task}: {sorted(missing)}")
    for source, (task, setup) in RECIPES.items():
        if not source.startswith("models/"):
            continue
        family = backend(source)
        steps = iter(runs[family, task])
        for item in (*setup, source):
            if item.removeprefix("models/") not in steps:
                raise ValueError(f"{source} needs {item} in the {family}/{task} run after its prerequisites")
    print(f"Verified {len(required)} examples across {len(runs)} training runs.")


def install_site(site, destination):
    # Public assets can also arrive from a synced source directory. Keep the
    # last clean upload intact if staging already contains a numbered copy.
    for path in site.rglob("*"):
        if re.search(r" [0-9]+(?:\.|$)", path.name):
            raise ValueError(f"Unexpected numbered file or directory in site: {path.relative_to(site)}")

    # File Provider can restore the *previous* build as numbered copies minutes
    # after publication. Exclude only the generated upload folder before writing.
    if destination.resolve() == OUTPUT:
        destination.mkdir(parents=True, exist_ok=True)
        if sys.platform == "darwin":
            subprocess.run(["/usr/bin/xattr", "-w", "com.apple.fileprovider.ignore#P", "1", destination],
                           check=True)
        for path in sorted(destination.rglob("*"), reverse=True):
            if path.is_symlink() or not (site / path.relative_to(destination)).exists():
                if path.is_dir() and not path.is_symlink():
                    path.rmdir()
                else:
                    path.unlink()
    shutil.copytree(site, destination, dirs_exist_ok=True)


def publish_site(destination, figures, preview):
    with TemporaryDirectory() as working:
        site = Path(working) / "site"
        subprocess.run(["pnpm", "exec", "astro", "build", "--outDir", site], cwd=DOCS, check=True,
                       env={**os.environ, "FIXER_DOCS_PREVIEWS": str(preview)})
        publish_figures(site, figures, json.loads(preview.read_text()))
        install_site(site, destination)


def main():
    if not __debug__:
        raise RuntimeError("The documentation checks require Python assertions")
    check_matrix()
    check_pages()
    # Finish the independent combinations even if one of them fails, so a
    # release run reports all broken examples in a single pass.
    failures = []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", type=Path, help="Build the site using the verified printouts and figures.")
    parser.add_argument("--refresh-previews", action="store_true", help="Update the development printouts and figures.")
    args = parser.parse_args()
    with TemporaryDirectory() as working:
        figures = Path(working) / "figures"
        outputs = Path(working) / "outputs"
        env = {**os.environ, "FIXER_DOCS_OUTPUTS": str(outputs)}
        if subprocess.run([sys.executable, DOCS / "check_data.py", "--figures"],
                          env={**env, "FIXER_DATA_FIGURES": str(figures / "data")}).returncode:
            failures.append("data")
        runs = {}
        for family, tasks in TASKS.items():
            for task in tasks:
                log = Path(working) / f"{family}-{task}.coverage"
                command = [sys.executable, DOCS / "check_models.py", "--family", family, "--task", task,
                           "--figures", figures / "models"]
                result = subprocess.run(command, env={**env, "FIXER_DOCS_COVERAGE": str(log)})
                if result.returncode:
                    failures.append(f"{family}/{task}")
                else:
                    runs[family, task] = log.read_text().splitlines()
        if failures:
            raise SystemExit(f"Documentation checks failed for {', '.join(failures)}")
        check_runs(runs)
        preview = Path(working) / "outputs.json"
        preview.write_text(assemble(outputs))
        if args.publish:
            publish_site(args.publish, figures, preview)
        if args.refresh_previews:
            shutil.copyfile(preview, DOCS / "outputs.json")
            shutil.copytree(figures, DOCS / "public/figures", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
