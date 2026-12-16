scores = model.compare(protocol if task == "id" else dataset, split="val")
print(scores.ranking.filter(items=["rank", "model", "score", "dice", "rank1"]).to_string(index=False))
