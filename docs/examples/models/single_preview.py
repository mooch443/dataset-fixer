model.visualize(
    dataset,
    split="val",
    samples=1,
    destination="validation.png",
    show=False,
    prediction_options={"gallery": gallery} if task == "id" else {},
)
