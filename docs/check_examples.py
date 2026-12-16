"""Require agreement between the published snippets, source capabilities and real runs."""
import ast
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from check_models import TASKS
from generate_api import SRC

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
    used = set()
    for path in (DOCS / "src/content/docs").rglob("*.mdx"):
        text = path.read_text()
        if re.search(r"```(?:py|python)\b", text):
            raise ValueError(f"Use <Example> with an executable source in {path}")
        used.update(re.findall(r'<Example\s+name="([^"]+)"', text))
    if files != used:
        raise ValueError(f"Published example inventory mismatch: {sorted(files ^ used)}")
    quickstart = (EXAMPLES / "data/open.py").read_text()
    if f"```python\n{quickstart}```" not in (DOCS.parent / "README.md").read_text():
        raise ValueError("Keep the README quickstart in sync with examples/data/open.py")


def main():
    if not __debug__:
        raise RuntimeError("The documentation checks require Python assertions")
    check_matrix()
    check_pages()
    # Finish the independent combinations even if one of them fails, so a
    # release run reports all broken examples in a single pass.
    failures = []
    if subprocess.run([sys.executable, DOCS / "check_data.py"]).returncode:
        failures.append("data")
    with TemporaryDirectory() as working:
        log = Path(working) / "executed"
        for family, tasks in TASKS.items():
            for task in tasks:
                command = [sys.executable, DOCS / "check_models.py", "--family", family, "--task", task]
                result = subprocess.run(command, env={**os.environ, "FIXER_DOCS_COVERAGE": str(log)})
                if result.returncode:
                    failures.append(f"{family}/{task}")
        if failures:
            raise SystemExit(f"Documentation checks failed for {', '.join(failures)}")
        executed = set(log.read_text().splitlines())
        required = {path.stem for path in (EXAMPLES / "models").glob("*.py")}
        if executed != required:
            raise ValueError(f"Model execution inventory mismatch: {sorted(required ^ executed)}")
        print(f"Verified {len(required)} examples across {sum(map(len, TASKS.values()))} training runs.")


if __name__ == "__main__":
    main()
