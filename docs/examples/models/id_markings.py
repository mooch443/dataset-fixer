effects = id.explain_markings(
    model,
    dataset,
    gallery=gallery,
    identity_id="individual-0000",
    patches=1,
    destination="id-markings.png",
    show=False,
)

print(effects[["clip_id", "effect"]])
