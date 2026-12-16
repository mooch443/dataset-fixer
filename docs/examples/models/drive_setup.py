import os
from pathlib import Path

# Demonstrate a synced folder locally without touching your real Drive.
folder = Path("MyDrive").resolve()
folder.mkdir()
os.environ["DATASET_FIXER_GDRIVE_DIR"] = str(folder)
