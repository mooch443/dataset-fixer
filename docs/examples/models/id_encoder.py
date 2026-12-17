from torch import nn
from dataset_fixer import id

def make_encoder():
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=5, stride=2),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )

backbone = id.register_backbone(
    "animal-crops",
    make_encoder,
    feature_dim=16,
    preprocessing={"resolution": 96},
)

print(make_encoder())
