if task == "polo":
    # Reload the POLO fork's predictor when switching from stills to video.
    model.unload()
recording = model.predict(video, destination="review")
print(recording.summary())
print(recording[0].video_path, recording[0].csv_path)
