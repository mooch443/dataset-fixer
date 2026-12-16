report = result.evaluate(split="val", samples=2, plots=0)
print(report.ranking)
print(report.location)
