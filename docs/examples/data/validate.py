from dataset_fixer import Dataset

dataset = Dataset.open(
    "animals",
    deep=True,
    errors="skip",
    workers=1,
    progress=False,
)

dataset.assert_trainable(
    required_splits=("train",),
    backend=False,
)

audit = dataset.validation_audit
print("Validation", audit["status"])
print("Skipped", audit["skipped_count"])
print("Fixed", audit["fixed_count"])
for warning in dataset.warnings:
    print(warning)
