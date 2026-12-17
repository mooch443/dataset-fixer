open_result = id.train(
    reserved,
    backbone=backbone,
    augmentations=id.default_augmentations(),
    config=replace(config, output_dir="open-run"),
)

print(open_result.bundle.path)
