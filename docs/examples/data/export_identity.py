import json
from dataset_fixer import synthetic

scenes = synthetic.generate(individuals=3, clips=3, frames_per_clip=4, seed=42)
crops = synthetic.identity(scenes)
portable = crops.export(
    destination="individuals", format="identity_manifest",
    copy_images=True, image_format="png",
)
manifest = portable.location / "samples.jsonl"
print(manifest)
with manifest.open() as records:
    first = json.loads(next(records))
print({key: first[key] for key in ("path", "identity_id", "clip_id", "frame_index", "split")})
