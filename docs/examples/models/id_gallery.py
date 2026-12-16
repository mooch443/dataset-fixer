gallery.save("animals.npz", copy_images=True)
restored = id.Gallery.load("animals.npz")
restored.validate(model)
print(restored.summary)
