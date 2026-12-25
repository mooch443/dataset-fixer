# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""RF-DETR encoder scheduling with stable native optimizer groups."""
from pytorch_lightning import Callback


def encoder_schedule(options, saved):
    """Consume framework options, leaving only a boolean for RF-DETR."""
    previous = saved or {"freeze_encoder": False, "trainable_encoder_blocks": None}
    freeze = options.pop("freeze_encoder", previous["freeze_encoder"])
    blocks = options.pop("trainable_encoder_blocks", previous["trainable_encoder_blocks"])
    if type(freeze) not in (bool, int) or freeze < 0:
        raise ValueError("freeze_encoder must be a boolean or a nonnegative epoch count")
    if blocks is not None and (type(blocks) is not int or blocks < 1):
        raise ValueError("trainable_encoder_blocks must be a positive integer or None")
    if freeze is True and blocks is not None:
        raise ValueError("Use an epoch count or False with trainable_encoder_blocks")
    plan = {"freeze_encoder": freeze or False, "trainable_encoder_blocks": blocks}
    # Python equates True and 1, but only the former freezes permanently.
    if saved and (plan != saved or (freeze is True) != (saved["freeze_encoder"] is True)):
        raise ValueError("Change freeze_encoder or trainable_encoder_blocks with weights= instead of resume=")
    options["freeze_encoder"] = freeze is True
    if blocks is not None or (freeze and freeze is not True):
        return EncoderSchedule(plan)
    return None


class EncoderSchedule(Callback):
    def __init__(self, plan):
        self.plan = plan
        self.delay = plan["freeze_encoder"]

    def setup(self, trainer, pl_module, stage):
        # Before optimizer creation, exclude only the permanently frozen prefix.
        if self.delay and trainer.world_size > 1:
            raise ValueError("Scheduled encoder unfreezing requires single-device training")
        model = pl_module.model
        encoder = model.backbone[0].encoder
        count = self.plan["trainable_encoder_blocks"]
        if count is not None:
            resolve = getattr(model, "_get_backbone_encoder_layers", None)
            layers = resolve() if resolve else encoder.get_submodule("encoder.encoder.layer")
            if not layers or count > len(layers):
                raise ValueError(f"trainable_encoder_blocks={count} exceeds the available {len(layers or [])} blocks")
            tail = {id(p) for layer in layers[-count:] for p in layer.parameters()}
            for p in encoder.parameters():
                if id(p) not in tail:
                    p.requires_grad_(False)

    def on_train_start(self, trainer, pl_module):
        # Resolve references after Lightning moves the model to its training device.
        encoder = pl_module.model.backbone[0].encoder
        self.params = [p for p in encoder.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("No trainable RF-DETR encoder parameters found")
        self.on_train_epoch_start(trainer, pl_module)

    def on_train_epoch_start(self, trainer, pl_module):
        # Keep the native per-layer LR schedule. AdamW skips parameters with no gradient.
        for p in self.params:
            p.requires_grad_(trainer.current_epoch >= self.delay)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["encoder_schedule"] = self.plan
