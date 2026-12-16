from dataset_fixer import Model

model = Model("local.pt")
print(model.name, model.kind)
print(model.path)
