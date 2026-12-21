from dataset_fixer import Dataset, DatasetValidationError

dataset = Dataset.open("animals")
try:
    dataset.assert_trainable(backend=False)
except DatasetValidationError as error:
    issue = error.issues[0]
    print(issue.message, issue.value)

dataset.assert_trainable(required_splits=("train",), backend=False)
print("Checked splits", dataset.splits)
