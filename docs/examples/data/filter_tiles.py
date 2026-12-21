from dataset_fixer import Dataset, synthetic

scenes = synthetic.generate(
    task="polo",
    individuals=3,
    clips=2,
    frames_per_clip=2,
    size=(384, 288),
    seed=7,
)

points = scenes.export(destination="points", format="yolo", visualize=False)
dataset = Dataset.open(points.data_yaml)

# %%
# Keep the background tiles so we can count what the filter removes.
grid = dataset.tile(tile_size=160, overlap=0, negative_tiles="all", visualize=False)
tiles = grid.export(destination="tiles", visualize=False)
labeled = tiles.filter(gt_annotated=True, split="train")
print("All tiles", len(tiles.trace().tiles))
print("With labels", labeled.manifest["view"]["n"])

sample = labeled.sample(3, split="train", seed=53)
sample.visualize(
    samples=3,
    columns=1,
    destination="points.png",
    show=False,
)
