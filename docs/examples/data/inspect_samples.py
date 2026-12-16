from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
labeled = dataset.filter(gt_annotated=True, split="train")
sample = labeled.sample(3, split="train", seed=53)
print(sample)
