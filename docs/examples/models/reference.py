if task == "segment":
    reference = dataset.export(
        destination="reference",
        format="semantic_masks",
        visualize=False,
    )
    mask_predictions = model.predict(reference, split="val")
    print("Frames with reference masks", len(mask_predictions))
