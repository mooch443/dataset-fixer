# Give every prediction export a key tied to its exact checkpoint.
details = model.describe()
export_name = df.bounded_slug(f"{model.name}-{model.hash()}")
print(export_name, details["task"], details["resolution"])
