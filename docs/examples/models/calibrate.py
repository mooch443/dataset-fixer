calibration = df.calibrate_prediction_thresholds(
    [model],
    reference if task == "segment" else dataset,
    split="val",
    group_by=lambda path: path.parent.name,
    thresholds=[0.25, 0.5, 0.75],
    folds=2,
)

print(calibration.recommendations)
