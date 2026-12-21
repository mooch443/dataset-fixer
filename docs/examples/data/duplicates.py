from pathlib import Path
from shutil import copy, copytree

# Simulate a validation photo and its label leaking into the training set.
root = Path(copytree("animals-split", "overlap"))
photo = min((root / "val/images").glob("*/*"))
label = root / "val/labels" / photo.parent.name / (photo.stem + ".txt")
copy(photo, root / "train/images")
copy(label, root / "train/labels")

# %%
from dataset_fixer import Dataset, DatasetValidationError

# The same bird photo appears in train and val.
try:
    Dataset.open(root, deep=True)
except DatasetValidationError as error:
    issue = error.issues[0]
    print(issue.message)

clean = Dataset.open(root, name="animals", duplicate_splits=("val", "train", "test"))
print("Excluded copies", clean.validation_audit["fixed_count"])

# %%
copy(clean.validation_audit["visualization"], "duplicate.png")
