gallery = model.enroll(protocol)
predictions = model.predict(protocol.queries["val"], gallery=gallery)
print(predictions[0])
