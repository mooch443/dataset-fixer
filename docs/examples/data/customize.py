from dataset_fixer import Dataset, MarkerStyle

dataset = Dataset.open("animals", workers=1, progress=False)
dataset.visualize(
    samples=3, columns=3, seed=53,
    zoom=True, context_fraction=0.25,
    label_fn=lambda path: path.stem,
    markers=MarkerStyle(color="#d5ff43", radius=4, shape="diamond"),
    line_width=2, outline_width=1,
    destination="detail.png", show=False,
)
