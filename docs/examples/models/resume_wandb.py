import dataset_fixer as df


def continue_run(source, config):
    dataset = df.Dataset.open("dataset")
    with df.TrainingSession(resume=source) as session:
        return session.train(dataset, config=config)


source = "https://forge.coreweave.com/wandb/team/project/runs/run123"
config = df.TrainingConfig(epochs=20)
start_training = False

print("Resume from", source)
print("Target epoch", config.epochs)

if start_training:
    continued = continue_run(source, config)
    print("Saved bundle", continued.bundle.path)
