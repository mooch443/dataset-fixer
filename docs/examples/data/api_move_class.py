from dataset_fixer import Dataset

dataset = Dataset.open("animals")
review = dataset.move_images_with_classes(
    ["bird"],
    to_split="test",
    group_by=lambda path: path.parent.name,
)

move = review.history[-1]["settings"]
print("Before", move["distribution_before"])
print("After", move["distribution_after"])
