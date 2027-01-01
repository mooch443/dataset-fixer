# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""RF-DETR block scheduling with stable native optimizer groups."""
from pytorch_lightning import Callback


def encoder_schedule(options, saved):
    return block_schedule("encoder", options, saved)


def block_schedule(part, options, saved):
    """Consume the schedule, passing only the native encoder flag to RF-DETR."""
    flag, limit = f"freeze_{part}", f"trainable_{part}_blocks"
    previous = saved or {}
    freeze = options.pop(flag, previous.get(flag, False))
    blocks = options.pop(limit, previous.get(limit))
    if type(freeze) not in (bool, int) or freeze < 0:
        raise ValueError(f"{flag} must be a boolean or a nonnegative epoch count")
    if blocks is not None and (type(blocks) is not int or blocks < 1):
        raise ValueError(f"{limit} must be a positive integer or None")
    if freeze is True and blocks is not None:
        raise ValueError(f"Use an epoch count or False with {limit}")
    plan = {flag: freeze or False, limit: blocks}
    # Python equates True and 1, but only the former freezes permanently.
    if saved and (plan != saved or (freeze is True) != (saved[flag] is True)):
        raise ValueError(f"Change {flag} or {limit} with weights= instead of resume=")
    if part == "encoder":
        options[flag] = freeze is True
        if freeze is True:
            return None
    if blocks is not None or freeze:
        return BlockSchedule(part, plan)
    return None


def decoder_parameters(model):
    """Exclude output heads even when RF-DETR also registers them on the decoder."""
    heads = (getattr(model, name, None) for name in ("bbox_embed", "class_embed", "keypoint_embed"))
    protected = {id(p) for head in heads if head is not None for p in head.parameters()}
    return [p for p in model.transformer.decoder.parameters() if id(p) not in protected]


class BlockSchedule(Callback):
    def __init__(self, part, plan):
        self.part = part
        self.plan = plan
        self.delay = plan[f"freeze_{part}"]
        self.count = plan[f"trainable_{part}_blocks"]

    @property
    def state_key(self):
        return f"{self.part}_schedule"

    def parameters(self, model):
        if self.part == "decoder":
            return decoder_parameters(model)
        return list(model.backbone[0].encoder.parameters())

    def setup(self, trainer, pl_module, stage):
        # Exclude only permanently frozen parameters before optimizer creation.
        if self.delay is True:
            for p in self.parameters(pl_module.model):
                p.requires_grad_(False)
            return
        if self.delay and trainer.world_size > 1:
            raise ValueError(f"Scheduled {self.part} unfreezing requires single-device training")
        if self.count is None:
            return
        model = pl_module.model
        if self.part == "decoder":
            layers = model.transformer.decoder.layers
        else:
            resolve = getattr(model, "_get_backbone_encoder_layers", None)
            layers = resolve() if resolve else model.backbone[0].encoder.get_submodule("encoder.encoder.layer")
        if not layers or self.count > len(layers):
            raise ValueError(f"trainable_{self.part}_blocks={self.count} exceeds the available {len(layers or [])} blocks")
        tail = {id(p) for layer in layers[-self.count:] for p in layer.parameters()}
        for p in self.parameters(model):
            if id(p) not in tail:
                p.requires_grad_(False)

    def on_train_start(self, trainer, pl_module):
        if self.delay is True:
            return
        self.params = [p for p in self.parameters(pl_module.model) if p.requires_grad]
        if not self.params:
            raise ValueError(f"No trainable RF-DETR {self.part} parameters found")
        self.on_train_epoch_start(trainer, pl_module)

    def on_train_epoch_start(self, trainer, pl_module):
        # AdamW skips parameters without gradients, retaining the native LR schedule.
        if self.delay is not True:
            for p in self.params:
                p.requires_grad_(trainer.current_epoch >= self.delay)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint[self.state_key] = self.plan
