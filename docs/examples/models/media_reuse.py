from dataclasses import replace

# Keep the photos and their order, but use the reviewer's image numbers.
review = [
    replace(image, image_id=f"review-{i}")
    for i, image in enumerate(inputs)
]

matches = cache.find_image_compatible(
    namespace="semantic",
    identity=identity,
    inputs=review,
)

print([row.image_id for row in matches])
