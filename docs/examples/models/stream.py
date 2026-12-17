for candidate, batch in models.iter_predictions(dataset, split="val", unload=True):
    print(candidate.name, batch.summary()["images"], "images")
