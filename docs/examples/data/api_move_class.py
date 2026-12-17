from dataset_fixer import Dataset

dataset = Dataset.open("animals")
review = dataset.move_images_with_classes(
    ["bird"],
    to_split="test",
    group_by=lambda path: path.parent.name,
)

print(review)
