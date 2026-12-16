from dataset_fixer import convert

# Write a local training layout for the Ultralytics trainer.
kind = convert.Kind.YOLO_SEM if task == "semantic_segment" else convert.Kind.YOLO
prepared = convert.prepare(dataset, kind, destination="prepared")
print(prepared.data_yaml)
