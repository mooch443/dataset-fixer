import json

queries = model.embed(protocol.queries["val"])
scores = gallery.scores([query.embedding for query in queries])
similarities = dict(zip(gallery.identities, scores[0].tolist()))
print(json.dumps(similarities, indent=4))
