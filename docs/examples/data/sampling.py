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

balanced = split.with_sampling(
    balance_by=("identity_id", "clip_id", "tracklet_id"),
    samples_per_epoch=128,
)

print(id.stats(balanced, by=("identity_id", "split")))
