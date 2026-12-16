by_name = models.predict(dataset, split="val")
for name, batch in by_name.items():
    print(name, sum(record.count > 0 for record in batch), "positive images")
