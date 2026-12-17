from dataset_fixer import bundle

config_for_export = bundle.Config(
    name=model.name,
    framework=model.kind,
    task=task,
    geometry=model.geometry,
    dataset={"name": dataset.name},
)

archive = bundle.create(
    config_for_export,
    bundle.Outcome(checkpoint=model.path),
    destination="exports",
)

print(archive)
