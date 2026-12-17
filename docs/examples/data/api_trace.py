from dataset_fixer import Dataset

exported = Dataset.open("animals-split")
trace = exported.trace()
print(trace.summary())
print(trace.datasets[0])
print(trace.samples[0])

record = trace.for_sample("IMG-Bird-10.jpeg")
print(record.output_image, "came from", record.original_image)
