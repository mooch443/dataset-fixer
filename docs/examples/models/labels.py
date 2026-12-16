# Keep a short title for the plot and a longer one for the results table.
print(df.model_label(model))
print(df.model_full_label(model))
for badge in df.model_badges(model):
    print(badge.text, badge.color)
