queries = model.embed(protocol.queries["val"])
scores = gallery.scores([query.embedding for query in queries])
print(dict(zip(gallery.identities, scores[0].tolist())))
