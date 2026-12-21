from dataset_fixer import Dataset, id, synthetic

scenes = synthetic.generate(
    individuals=3,
    clips=3,
    frames_per_clip=4,
    seed=42,
)

crops = synthetic.identity(scenes)
dataset = Dataset.open(crops.location / "samples.jsonl", format="identity_manifest")
held_out = dataset.holdout(clip_id="clip-0002", to_split="test")
counts = id.stats(held_out, by=("identity_id", "split"))
print(counts.pivot(index="identity_id", columns="split", values="samples"))
held_out.visualize(
    samples=3,
    columns=1,
    split="test",
    destination="crops.png",
    show=False,
)
