from dataset_fixer import TrainingEvent
from dataset_fixer.training import TrainingCallback


def show_epoch(event: TrainingEvent):
    if event.name == "epoch_end":
        print("Completed epoch", event.epoch + 1)


callback: TrainingCallback = show_epoch
callback(TrainingEvent(name="epoch_end", epoch=0))
