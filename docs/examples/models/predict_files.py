from dataset_fixer import Dataset, Model

model = Model("animals-model.zip")
dataset = Dataset.open("dataset")
predictions = model.predict(dataset, split="val")
summary = predictions.summary()
print(summary["images"], "images,", summary["predictions"], "predictions")
print(predictions[0])
