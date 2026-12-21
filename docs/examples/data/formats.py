from dataset_fixer import synthetic

scenes = synthetic.generate(
    task="segment",
    individuals=3,
    clips=1,
    frames_per_clip=3,
)

# %%
from dataset_fixer import DatasetValidationError

# These three frames include a shape that needs more than one YOLO polygon.
destinations = {
    "yolo": "polygons",
    "semantic_masks": "polygon-masks",
}

try:
    scenes.export_formats(destinations, visualize=False)
except DatasetValidationError as error:
    issue = error.issues[0]
    print(issue.message)

exports = scenes.export_formats(destinations, allow_lossy=True, visualize=False)

print(exports["yolo"].data_yaml)
print(exports["semantic_masks"].mask_dirs)
