import json
from dataset_fixer import Geometry

# Check how a 256-pixel tile fits a model that expects 512 pixels.
geometry = Geometry.create(native_tile_size=256, input_size=512)
print(json.dumps(geometry.as_dict(), indent=4))
