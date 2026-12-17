from dataset_fixer import Dataset, MarkerStyle
from dataset_fixer.visualization import render_annotated_sample

photos = Dataset.open("animals")
bird = next(row for row in photos._samples if row.image_path.name == "IMG-Bird-10.jpeg")
for labels, filename in [(False, "animal.jpg"), (True, "animal-annotated.jpg")]:
    crop = render_annotated_sample(
        bird,
        photos.task,
        photos._metadata,
        crop_bounds=(105, 50, 425, 250),
        resize_to=(960, 600),
        markers=MarkerStyle(
            color="#d5ff43",
            show_boxes=labels,
            label_size=34,
        ),
        line_width=5,
        outline_width=5,
    )

    crop.save(filename, quality=92, optimize=True)
    print(filename, crop.size)
