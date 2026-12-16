# Release the runtime once the validation predictions are in memory.
model.unload()
print("Runtime loaded", model.loaded)
print("Images available", len(predictions))
