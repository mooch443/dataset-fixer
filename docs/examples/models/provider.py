# Include the experiment notes while preserving both native checkpoints.
from pathlib import Path

notes = Path("notes.txt")
notes.write_text("Each clip belongs to exactly one split.\n")

class WithNotes:
    config = df.CheckpointConfig(every_n_epochs=1)

    def checkpoints(self, trainer, defaults):
        return replace(defaults, files={
            **defaults.files,
            "notes.txt": notes,
        })

# Check what would be saved before using checkpointing=WithNotes() in another run.
selected = WithNotes().checkpoints(trainer=None, defaults=result.checkpoints)
print(selected.best, selected.files["notes.txt"])
