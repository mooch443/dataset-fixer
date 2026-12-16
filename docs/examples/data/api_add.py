from dataset_fixer import Dataset

dataset = Dataset.open("animals")
first = dataset.sample(3, split="train", seed=3)
second = dataset.sample(3, split="train", seed=53)
review = first.add(second)
print(review)
