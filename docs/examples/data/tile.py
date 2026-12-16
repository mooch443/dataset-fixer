from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
planned = dataset.tile(
    mode="grid", tile_size=256, overlap=0.25, negative_tiles="none",
)

step = planned.history[-1]
print(step["operation"], step["status"])
print("Tile size", step["settings"]["tile_size"])
print("Overlap", step["settings"]["overlap"])
