from dataset_fixer import id, synthetic

scenes = synthetic.generate(
    individuals=3,
    clips=3,
    frames_per_clip=4,
    seed=42,
)

crops = synthetic.identity(scenes)
split = crops.split(
    {
        "train": 2,
        "val": 1,
    },
    group_by="clip_id",
    seed=42,
)

limited = split.limit_coverage({"individual-0000": {"clips": 1}})
counts = id.stats(limited, by=("identity_id", "split"))
print(counts[["identity_id", "split", "clips"]])
