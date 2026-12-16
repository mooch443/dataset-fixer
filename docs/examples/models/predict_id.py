model = result.model
gallery = model.enroll(protocol)
predictions = model.predict(protocol.queries["val"], gallery=gallery)
print(predictions[0].identity_id, predictions[0].similarity)
