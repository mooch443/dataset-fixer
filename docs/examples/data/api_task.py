from dataset_fixer import Dataset, Task

dataset = Dataset.open("animals")
expected = Task.parse("boxes")
print("Ready for box detection", dataset.task == expected)
