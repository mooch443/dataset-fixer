from pathlib import Path
from pprint import pprint
from shutil import copy, copytree

from dataset_fixer import Dataset

# Simulate a validation photo and its label leaking into the training set.
root = Path(copytree("animals-split", "overlap"))
photo = min((root / "val/images").glob("*/*"))
label = root / "val/labels" / photo.parent.name / (photo.stem + ".txt")
copy(photo, root / "train/images")
copy(label, root / "train/labels")

clean = Dataset.open(root, name="animals", duplicate_splits=("val", "train", "test"))
pprint(clean.validation_audit)
print(clean.warnings[0])
copy(clean.validation_audit["visualization"], "duplicate.png")
