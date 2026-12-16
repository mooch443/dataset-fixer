from dataset_fixer import id

box_crops = id.from_dataset(scenes, identity="identity_id")
counts = id.stats(box_crops)
print(counts[["identity_id", "samples", "clips"]])
