from pathlib import Path
from shutil import copytree

from dataset_fixer import Dataset, DatasetValidationError

# Put an unknown class ID in one label of a disposable copy.
dataset = Dataset.open("animals")
root = Path(copytree(dataset.location, "invalid"))
label = min((root / "train/labels").rglob("*.txt"))
label.write_text("99 0.5 0.5 0.2 0.2\n")

try:
    Dataset.open(root, errors="raise")
except DatasetValidationError as error:
    for issue in error.issues:
        print(issue.format())
