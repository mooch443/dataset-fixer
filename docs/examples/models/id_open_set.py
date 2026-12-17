from dataset_fixer import id

reserved = id.Protocol.open_set(
    dataset,
    unknown_identities={"val": ["individual-0002"]},
    gallery_samples=2,
)

print(id.stats(reserved.training))
