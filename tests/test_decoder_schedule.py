"""RF-DETR decoder schedules and shared prediction heads."""
from types import SimpleNamespace

import pytest
import torch

from dataset_fixer.training.rf_encoder import block_schedule, decoder_parameters


@pytest.mark.parametrize("delay,count", [(True, None), (1, None), (False, 2), (1, 2)])
def test_decoder_schedule_pose(delay, count):
    from rfdetr.config import KeypointTrainConfig, RFDETRKeypointPreviewConfig
    from rfdetr.training.module_model import RFDETRModelModule
    mc = RFDETRKeypointPreviewConfig(pretrain_weights=None, resolution=96, positional_encoding_size=8,
                                     num_classes=3, num_keypoints_per_class=[9]*3, device="cpu")
    module = RFDETRModelModule(mc, KeypointTrainConfig(dataset_dir="."), load_encoder_weights=False)
    m = module.model
    decoder = m.transformer.decoder
    trainer = SimpleNamespace(current_epoch=0, world_size=1)
    options = dict(freeze_decoder=delay, trainable_decoder_blocks=count)
    cb = block_schedule("decoder", options, None)
    assert options == {}
    cb.setup(trainer, module, "fit")
    optim = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad])
    eligible = set(decoder_parameters(m))
    if count:
        eligible &= set(decoder.layers[-count:].parameters())
    trainable = set(optim.param_groups[0]["params"])
    assert trainable.intersection(decoder_parameters(m)) == (set() if delay is True else eligible)
    cb.on_train_start(trainer, module)
    for epoch in (0, 1, 2):
        trainer.current_epoch = epoch
        cb.on_train_epoch_start(trainer, module)
        enabled = {p for p in decoder_parameters(m) if p.requires_grad}
        assert enabled == (eligible if delay is not True and epoch >= delay else set())
        for head in [m.keypoint_embed, m.transformer.enc_out_keypoint_embed, m.bbox_embed, m.class_embed]:
            assert all(p.requires_grad and p in trainable for p in head.parameters())
    saved = {}
    cb.on_save_checkpoint(trainer, module, saved)
    assert block_schedule("decoder", {}, saved["decoder_schedule"]).plan == cb.plan
    with pytest.raises(ValueError, match="weights="):
        block_schedule("decoder", {"freeze_decoder": 1 if delay is True else 3}, cb.plan)


@pytest.mark.parametrize("options", [dict(freeze_decoder=-1), dict(freeze_decoder=1.5),
                                     dict(trainable_decoder_blocks=0), dict(trainable_decoder_blocks=True),
                                     dict(freeze_decoder=True, trainable_decoder_blocks=1)])
def test_invalid_decoder_options(options):
    with pytest.raises(ValueError, match="decoder"):
        block_schedule("decoder", options, None)


def test_shared_heads_and_gradient_flow():
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    decoder.bbox_embed = torch.nn.Linear(4, 4)
    model = SimpleNamespace(transformer=SimpleNamespace(decoder=decoder), bbox_embed=decoder.bbox_embed,
                            keypoint_embed=torch.nn.Linear(4, 9))
    module = SimpleNamespace(model=model)
    cb = block_schedule("decoder", {"freeze_decoder": True}, None)
    cb.setup(SimpleNamespace(world_size=1), module, "fit")
    features = torch.ones(3, 4, requires_grad=True)
    model.keypoint_embed(decoder.layers[0](features)).sum().backward()
    assert features.grad is not None
    assert decoder.layers[0].weight.grad is None
    assert model.keypoint_embed.weight.grad is not None and model.bbox_embed.weight.requires_grad
    cb = block_schedule("decoder", {"trainable_decoder_blocks": 2}, None)
    with pytest.raises(ValueError, match="exceeds"):
        cb.setup(SimpleNamespace(world_size=1), module, "fit")
