encoder = open_result.model
known = encoder.enroll(reserved)
cutoff = encoder.calibrate(
    reserved.queries["val"], gallery=known,
    unknown_identities=reserved.unknown_identities["val"],
)
print(cutoff.threshold)
