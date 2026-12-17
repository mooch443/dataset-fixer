from shutil import copyfileobj

# Keep existing checkpoints safe if you run this twice in the same folder.
files = [
    (result.best_weights, "local.pt"),
    (result.bundle.path, "animals-model.zip"),
]

for path, filename in files:
    with path.open("rb") as source_file, open(filename, "xb") as target:
        copyfileobj(source_file, target)
