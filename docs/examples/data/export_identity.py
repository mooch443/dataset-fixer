from dataset_fixer import synthetic

scenes = synthetic.generate(individuals=3, clips=3, frames_per_clip=4, seed=42)
crops = synthetic.identity(scenes)
portable = crops.export(
    destination="individuals", format="identity_manifest",
    copy_images=True, image_format="png",
)
print(portable.location / "samples.jsonl")
