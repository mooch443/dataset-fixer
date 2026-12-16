from dataset_fixer import Dataset

exported = Dataset.open("animals-split")
updated = exported.update(dest="animals-updated")
print(updated.manifest_path)
