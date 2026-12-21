from pathlib import Path
from shutil import copytree

from dataset_fixer import Dataset

# Put an unknown class ID in one label of a disposable copy.
dataset = Dataset.open("animals")
root = Path(copytree(dataset.location, "invalid"))
label = min((root / "train/labels").rglob("*.txt"))
original = label.read_text()
label.write_text("99 " + original.split(maxsplit=1)[1])

# %%
from dataset_fixer import Dataset, DatasetValidationError

# One bird label in this copy uses class 99 instead of 2.
try:
    Dataset.open(root)
except DatasetValidationError as error:
    issue = error.issues[0]
    print(label.name, issue.message, issue.value)

partial = Dataset.open(root, errors="skip")
print("Skipped", partial.validation_audit["skipped_count"])

# After checking the photo, restore its original class and coordinates.
label.write_text(original)
corrected = Dataset.open(root)
print("After correction", corrected.validation_audit["status"])
