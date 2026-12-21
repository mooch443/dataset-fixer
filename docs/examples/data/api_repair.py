from pathlib import Path
from shutil import copy
from tempfile import mkdtemp

from dataset_fixer import Dataset

photos = Dataset.open("animals")
root = Path(mkdtemp(prefix="outlines-", dir="."))
for folder in ("images", "labels"):
    (root / "train" / folder).mkdir(parents=True)
copy(photos.location / "data.yaml", root)
copy(photos.location / "train/images/bird-b/IMG-Bird-10.jpeg", root / "train/images")
label = root / "train/labels/IMG-Bird-10.txt"

# %%
from dataset_fixer import Dataset, DatasetValidationError, PolygonRepairConfig

# Draw a crossed outline on a copy of the bird photo.
label.write_text(
    "2 0.22 0.44 0.32 0.43 0.43 0.32 0.41 0.40 0.38 0.35 "
    "0.46 0.33 0.54 0.43 0.45 0.53 0.33 0.47 0.22 0.49\n"
)

try:
    Dataset.open(root, task="segment")
except DatasetValidationError as error:
    issue = error.issues[0]
    print("Rejected", label.name, issue.message)

result = Dataset.open(
    root,
    task="segment",
    polygon_repair=PolygonRepairConfig(),
)
audit = result.validation_audit
print("Fixed", audit["fixed_count"], "Skipped", audit["skipped_count"])
