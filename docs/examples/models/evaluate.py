report = result.evaluate(
    split="val",
    samples=2,
    plots=0,
)

columns = ["rank", "model", "score", "dice", "rank1"]
print(report.ranking.filter(items=columns).to_string(index=False))
print(report.location)
