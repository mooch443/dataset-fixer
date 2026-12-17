cutoff.save("rejection.json")
restored_cutoff = id.RejectionCalibration.load("rejection.json")
restored_cutoff.validate(encoder, known)

matches = encoder.predict(
    reserved.queries["val"],
    gallery=known,
    mode="open",
    rejection=restored_cutoff,
)

print("Rejected queries", sum(match.rejected for match in matches))
