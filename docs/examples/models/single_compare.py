scores = model.compare(protocol if task == "id" else dataset, split="val")
columns = ["rank", "model", "score", "dice", "rank1"]
print(scores.ranking.filter(items=columns).to_string(index=False))
