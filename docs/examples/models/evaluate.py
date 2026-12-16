report = result.evaluate(split="val", samples=2, plots=0)
print(report.ranking.filter(items=["rank", "model", "score", "dice", "rank1"]).to_string(index=False))
print(report.location)
