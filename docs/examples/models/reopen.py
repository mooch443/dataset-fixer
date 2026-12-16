from zipfile import ZipFile
from dataset_fixer import Model

with ZipFile("animals-model.zip") as archive:
    print("animals-model.zip")
    for name in archive.namelist():
        print("   ", name)

restored = Model("animals-model.zip")
print(restored.name, restored.task)
