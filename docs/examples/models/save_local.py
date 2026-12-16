from shutil import copyfileobj

# Keep existing checkpoints safe if you run this twice in the same folder.
for path, filename in [(result.best_weights, "local.pt"), (result.bundle.path, "animals-model.zip")]:
    with path.open("rb") as source_file, open(filename, "xb") as target:
        copyfileobj(source_file, target)
