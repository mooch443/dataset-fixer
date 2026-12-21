from dataset_fixer import Dataset, MarkerStyle

dataset = Dataset.open("animals")
style = MarkerStyle(color="#d5ff43")
print(style)
dataset.visualize(
    samples=3,
    columns=1,
    seed=53,
    zoom=True,
    context_fraction=0.25,
    label_fn=lambda path: path.stem,
    markers=style,
    line_width=2,
    outline_width=1,
    destination="detail.png",
    show=False,
)
