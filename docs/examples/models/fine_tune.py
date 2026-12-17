from dataclasses import replace
import dataset_fixer as df

base = result.bundle.path
tuning = replace(result.config, epochs=1, output_dir="fine-tuned")
if "pretrain_weights" in tuning.backend_options.get("model", {}):
    # RF-DETR now gets its weights from the bundle.
    options = dict(tuning.backend_options)
    options["model"] = dict(options["model"])
    del options["model"]["pretrain_weights"]
    tuning = replace(tuning, backend_options=options)

with df.TrainingSession() as session:
    tuned = df.train(
        result.dataset,
        weights=base,
        config=tuning,
        session=session,
    )

print("Base model", base)
print("Fine-tuned model", tuned.bundle.path)
