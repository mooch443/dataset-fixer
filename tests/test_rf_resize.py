"""RF-DETR resize modes, including the native transform and prediction boundaries."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import dataset_fixer as df
from conftest import make_yolo_dataset
from dataset_fixer.model import ModelInput
from dataset_fixer.rfdetr_engine import predict_inputs
from dataset_fixer.training.backends import prepare_data, rfdetr_configs, rfdetr_data_module, rfdetr_train_config
from dataset_fixer.training.preview import _rf_preview_dataset
from dataset_fixer.training.selection import select


def setup_run(tmp_path, mode, **kwargs):
    root = make_yolo_dataset(tmp_path / "data", task="detect", size=(320, 180))
    ds = df.Dataset.open(root, progress=False)
    cfg = df.TrainingConfig(resolution=288, device="cpu", batch_size=2, workers=0, epochs=1,
                            output_dir=tmp_path / "run", augmentation_samples=1,
                            backend_options=dict(resize_mode=mode, model={"pretrain_weights": None}, **kwargs))
    result = SimpleNamespace(dataset=ds, selection=select(ds, type=df.ModelTypes.RFDETR, s="n", config=cfg),
                             config=cfg, auxiliary_files={})
    prepare_data(result)
    return result


@pytest.mark.parametrize("mode,height", [("letterbox", 288), ("rectangular", 192)])
@pytest.mark.parametrize("aug", [None, {}, {"Affine": {"p": 1.0, "keep_ratio": True, "rotate": [0, 0]}}])
def test_train_val_preview(tmp_path, mode, height, aug):
    run = setup_run(tmp_path, mode)
    variant, mc, opts = rfdetr_configs(run.selection, run.config, run.prepared, aug)
    tc = rfdetr_train_config(variant, dataset_dir=str(run.prepared.location), dataset_file="yolo", **opts)
    assert tc.model_dump()["resize_mode"] == mode
    data = rfdetr_data_module(mc, tc)
    data.setup("fit")
    for ds in (data._dataset_train, data._dataset_val, _rf_preview_dataset(run, run.prepared, aug)):
        image, target = ds[0]
        assert tuple(image.shape) == (3, height, 288)
        assert target["boxes"][0].tolist() == pytest.approx([.5, .5, .25, .25*162/height], abs=.001)


@pytest.mark.parametrize("mode,height", [("letterbox", 288), ("rectangular", 192)])
@pytest.mark.parametrize("device", ["cpu", "mps", "cuda", "cuda:1"])
def test_predict_boxes(tmp_path, mode, height, device, monkeypatch):
    import rfdetr
    path = tmp_path / "image.png"
    Image.new("RGB", (320, 180)).save(path)
    checkpoint = tmp_path / "model.pth"
    torch.save(dict(model_name="RFDETRNano", model_config=dict(patch_size=16, num_windows=2, resolution=288),
                    args=dict(resize_mode=mode)), checkpoint)
    model = df.Model(checkpoint, kind="rfdetr", task="detect")

    # Exercise the actual autocast context on CPU runners without allocating CUDA tensors.
    cuda = device.startswith("cuda")
    from dataset_fixer.rfdetr_engine import mps_autocast_enabled
    backend = torch.device(device).type
    amp = (cuda or (backend == "mps" and mps_autocast_enabled(None))) and mode == "rectangular"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)

    def predict(image, shape, **kwargs):
        assert torch.is_inference_mode_enabled()
        assert torch.is_autocast_enabled(backend) is amp
        if amp:
            assert torch.get_autocast_dtype(backend) == torch.float16
        assert image.size == (288, height) and shape == (height, 288)
        top = (height - 162) // 2
        return SimpleNamespace(xyxy=np.array([[0, 0, 2, 2], [9, top + 9, 279, top + 153]]),
                               confidence=[.5, .9], class_id=[0, 1])

    monkeypatch.setattr(rfdetr, "from_checkpoint", lambda *a, **kw: SimpleNamespace(
        predict=predict, inference=lambda **opts: SimpleNamespace(predict=predict)))
    item = ModelInput("id", path, 320, 180, "image.png")
    for _ in range(2):
        output, _, settings = predict_inputs(model, [item], resolution=None, confidence=.2, device=device,
                                              progress=False, backend="native", rectangular_inference="dynamic")
        assert not torch.is_autocast_enabled(backend)
        assert settings["autocast"] is amp
        assert settings["inference_dtype"] == ("float16" if cuda or amp else "float32")
        assert settings["optimized_for_inference"] is (mode == "letterbox")
        assert len(output["id"]) == 1
        assert output["id"][0].class_id == 1
        assert output["id"][0].bbox == pytest.approx((10, 10, 310, 170))


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr("dataset_fixer.convert.cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr("dataset_fixer.training.session.cache_root", lambda: tmp_path / "cache")


@pytest.mark.parametrize("frozen", [False, True])
def test_mixed_shapes_and_backward(tmp_path, frozen):
    from rfdetr import RFDETRModelModule
    run = setup_run(tmp_path, "rectangular")
    variant, mc, opts = rfdetr_configs(run.selection, run.config, run.prepared, {})
    tc = rfdetr_train_config(variant, dataset_dir=str(run.prepared.location), dataset_file="yolo", **opts)
    data = rfdetr_data_module(mc, tc)
    data.setup("fit")
    image, target = data._dataset_val[0]
    portrait = (image.transpose(1, 2), {**target, "boxes": target["boxes"][:, [1, 0, 3, 2]],
                                       "size": target["size"].flip(0), "orig_size": target["orig_size"].flip(0)})
    model = RFDETRModelModule(mc.model_copy(update={"freeze_encoder": frozen}), tc).model
    for other, shape in [((image, target), (192, 288)), (portrait, (288, 288))]:
        batch, targets = data._collate_fn([(image, target), other])
        assert tuple(batch.tensors.shape[-2:]) == shape
        if other is portrait:
            assert batch.mask[0, 192:, :].all() and batch.mask[1, :, 192:].all()
        model.zero_grad()
        out = model(batch, targets)
        out["pred_logits"].mean().backward()
        encoder = list(model.backbone[0].encoder.parameters())
        assert any(p.requires_grad for p in encoder) is not frozen
        assert any(p.grad is not None for p in encoder) is not frozen
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.class_embed.parameters())


def test_modes_and_resume(tmp_path, monkeypatch):
    from dataclasses import replace
    run = setup_run(tmp_path, "native")
    def options(**kwargs):
        config = replace(run.config, backend_options=kwargs)
        return rfdetr_configs(run.selection, config, run.prepared, {})[2]
    assert options() == options(resize_mode="native")
    with pytest.raises(ValueError, match="resize_mode"):
        options(resize_mode="wrong")
    with pytest.raises(ValueError, match="multi_scale"):
        options(resize_mode="rectangular", multi_scale=True)
    _, mc, _ = rfdetr_configs(run.selection, run.config, run.prepared, {})
    monkeypatch.setattr("dataset_fixer.rfdetr_engine.checkpoint_metadata", lambda path: dict(
        model_name="RFDETRNano", model_config=mc.model_dump(), training_config={"resize_mode": "letterbox"}))
    run.selection = replace(run.selection, resume=tmp_path / "last.ckpt")
    assert options()["resize_mode"] == "letterbox"
    with pytest.raises(ValueError, match="weights="):
        options(resize_mode="rectangular")


def test_mps_autocast_override_and_prediction_cache(tmp_path, monkeypatch):
    import rfdetr
    from dataset_fixer.comparison.specs import parse_models
    from dataset_fixer.rfdetr_engine import mps_autocast_enabled
    if not mps_autocast_enabled(None):
        pytest.skip("This PyTorch build lacks MPS autocast")
    image = tmp_path / "frame.png"
    Image.new("RGB", (160, 90)).save(image)
    checkpoint = tmp_path / "model.pth"
    torch.save(dict(model_name="RFDETRNano", model_config=dict(patch_size=16, num_windows=2, resolution=96),
                    args=dict(resize_mode="rectangular")), checkpoint)
    calls = []

    def predict(*args, **kwargs):
        calls.append(torch.is_autocast_enabled("mps"))
        return SimpleNamespace(xyxy=np.array([[10., 15., 30., 40.]]), confidence=[.75], class_id=[0])

    monkeypatch.setattr(rfdetr, "from_checkpoint", lambda *args, **kwargs: SimpleNamespace(predict=predict))
    model = df.Model(checkpoint, device="mps", resolution=96, settings={"rectangular_inference": "dynamic"})
    full = {"mps_autocast": False}
    fp32_model = df.Model(checkpoint, device="mps", resolution=96, settings=full)
    assert parse_models([model])[0].inference_overrides["mps_autocast"] is True
    assert parse_models([fp32_model])[0].inference_overrides["mps_autocast"] is False
    options = dict(prediction_cache=tmp_path / "predictions", progress=False)
    assert model.predict(image, **options).settings["autocast"] is True
    with torch.autocast("mps", dtype=torch.float16):
        assert model.predict(image, settings=full, **options).settings["autocast"] is False
        assert torch.is_autocast_enabled("mps")
    model.predict(image, cache_only=True, **options)
    fp32_model.predict(image, cache_only=True, **options)
    assert calls == [True, False]
    with pytest.raises(ValueError, match="mps_autocast"):
        model.predict(image, settings={"mps_autocast": "false"}, **options)


def test_mps_autocast_unavailable(monkeypatch):
    from dataset_fixer.rfdetr_engine import mps_autocast_enabled
    monkeypatch.setattr(torch.amp.autocast_mode, "is_autocast_available", lambda device: False, raising=False)
    assert not mps_autocast_enabled(None)
    assert not mps_autocast_enabled(False)
    with pytest.raises(ValueError, match="does not support"):
        mps_autocast_enabled(True)


def test_byte_transfer_and_preview(tmp_path):
    from dataclasses import replace
    import rfdetr
    from dataset_fixer.training.preview import _rf_pixels
    run = setup_run(tmp_path, "rectangular")
    cfg = replace(run.config, device="cuda:0")
    _, mc, opts = rfdetr_configs(run.selection, cfg, run.prepared, {})
    if "uint8_transfer" not in rfdetr.config.TrainConfig.model_fields:
        assert "uint8_transfer" not in opts
        return
    assert opts["uint8_transfer"] is True
    cfg = replace(cfg, backend_options={**cfg.backend_options, "uint8_transfer": False})
    assert rfdetr_configs(run.selection, cfg, run.prepared, {})[2]["uint8_transfer"] is False
    variant, mc, opts = rfdetr_configs(run.selection, run.config, run.prepared, {})
    samples = []
    for enabled in (False, True):
        tc = rfdetr_train_config(variant, dataset_dir=str(run.prepared.location), dataset_file="yolo",
                                 **{**opts, "uint8_transfer": enabled})
        data = rfdetr_data_module(mc, tc)
        data.setup("fit")
        item = data._dataset_train[0]
        if enabled:
            assert item[0].dtype == torch.uint8
            np.testing.assert_array_equal(_rf_pixels(item[0]), item[0].permute(1, 2, 0).numpy())
        batch = data._collate_fn([item])
        samples.append(data.transfer_batch_to_device(batch, torch.device("cpu"), 0)[0].tensors)
    torch.testing.assert_close(*samples, atol=1e-6, rtol=1e-5)


def test_native_long_edge_above_coco_cap(tmp_path):
    run = setup_run(tmp_path, "rectangular")
    from dataclasses import replace
    variant, mc, opts = rfdetr_configs(run.selection, replace(run.config, resolution=3008), run.prepared, {})
    tc = rfdetr_train_config(variant, dataset_dir=str(run.prepared.location), dataset_file="yolo", **opts)
    data = rfdetr_data_module(mc, tc)
    data.setup("fit")
    for ds in (data._dataset_train, data._dataset_val):
        image, target = ds[0]
        assert image.shape == (3, 1696, 3008)
        assert target["boxes"][0].tolist() == pytest.approx([.5, .5, .25, .25*1692/1696])


def test_rectangular_strategy_and_shape_cache(tmp_path, monkeypatch):
    import rfdetr
    from dataset_fixer.rfdetr_engine import rectangular_strategy, predict_inputs
    assert rectangular_strategy("auto", "cpu") == "dynamic"
    assert rectangular_strategy("auto", "mps", False) == "dynamic"
    with pytest.raises(ValueError, match="rectangular_inference"):
        rectangular_strategy("bad", "cuda")
    if "full_step_cuda_graph" not in rfdetr.config.ModelConfig.model_fields:
        assert rectangular_strategy("auto", "cuda") == "dynamic"
        with pytest.raises(ValueError, match="1.14"):
            rectangular_strategy("fixed", "cuda")
        return
    assert rectangular_strategy("auto", "cuda") == "fixed"
    checkpoint = tmp_path / "model.pth"
    torch.save(dict(model_name="RFDETRNano", model_config=dict(patch_size=16, num_windows=2, resolution=288,
                    positional_encoding_size=18), args=dict(resize_mode="rectangular")), checkpoint)
    model = df.Model(checkpoint, kind="rfdetr", task="detect")
    loads = []
    def load(path, resolution, device, positional_encoding_size):
        assert positional_encoding_size == 18
        loads.append(resolution)
        def predict(canvas, shape, **kwargs):
            assert shape == resolution == canvas.size[::-1]
            return SimpleNamespace(xyxy=np.array([[0, 0, *canvas.size]]), confidence=[.8], class_id=[0])
        def inference(compile, dtype):
            assert not compile and dtype == torch.float16
            return SimpleNamespace(predict=predict)
        return SimpleNamespace(inference=inference)
    monkeypatch.setattr(rfdetr, "from_checkpoint", load)
    items = []
    for i, size in enumerate([(320, 180), (180, 320), (320, 180), (320, 320), (180, 320)]):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", size).save(path)
        items.append(ModelInput(str(i), path, *size, path.name))
    output, _, settings = predict_inputs(model, items, resolution=None, confidence=.2, device="cuda",
                                         progress=False, backend="native")
    assert settings["optimized_for_inference"] and not settings["autocast"]
    assert loads == [(192, 288), (288, 192), (288, 288), (288, 192)]
    for item in items:
        assert output[item.image_id][0].bbox == pytest.approx((0, 0, item.width, item.height))


def test_long_square_graph_policy(tmp_path, monkeypatch):
    from dataclasses import replace
    import sys
    run = setup_run(tmp_path, "native")
    monkeypatch.setattr(sys, "platform", "linux")
    def graph(mode="native", epochs=3000, model=None, **extra):
        config = replace(run.config, resolution=3008, device="cuda", epochs=epochs, backend_options={
            "resize_mode": mode, "multi_scale": False, "model": model or {}, **extra})
        return getattr(rfdetr_configs(run.selection, config, run.prepared, {})[1], "full_step_cuda_graph", None)
    if graph() is None:
        return
    assert graph() is True
    assert not graph(epochs=2999)
    assert not graph(devices=2)
    assert not graph(epochs=1)
    assert not graph(grad_accum_steps=2)
    assert not graph("rectangular")
    assert not graph("letterbox")
    assert not graph(model={"full_step_cuda_graph": False})
    assert not graph(model={"freeze_encoder": 10})
    with pytest.raises(ValueError, match="CUDA graphs"):
        graph(model={"freeze_encoder": 10, "full_step_cuda_graph": True})
    assert graph(epochs=1, model={"full_step_cuda_graph": True})

    _, mc, _ = rfdetr_configs(run.selection, replace(run.config, resolution=3008), run.prepared, {})
    monkeypatch.setattr("dataset_fixer.rfdetr_engine.checkpoint_metadata", lambda path: dict(
        model_name="RFDETRNano", model_config=mc.model_dump(), training_config={}))
    run.selection = replace(run.selection, resume=tmp_path / "last.ckpt")
    assert not graph()


@pytest.mark.parametrize("frozen", [False, True])
def test_encoder_freeze_from_checkpoint(tmp_path, monkeypatch, frozen):
    from dataclasses import replace

    run = setup_run(tmp_path, "rectangular")
    _, mc, _ = rfdetr_configs(run.selection, run.config, run.prepared, {})
    monkeypatch.setattr("dataset_fixer.rfdetr_engine.checkpoint_metadata", lambda path: dict(
        model_name="RFDETRNano", model_config={**mc.model_dump(), "freeze_encoder": frozen},
        training_config={"resize_mode": "rectangular"}))

    def configure(source, **options):
        selection = replace(run.selection, **{source: tmp_path / "model.pth"})
        config = replace(run.config, backend_options={"resize_mode": "rectangular", "model": options})
        return rfdetr_configs(selection, config, run.prepared, {})[1]

    assert configure("weights").freeze_encoder is False
    assert configure("weights", freeze_encoder=not frozen).freeze_encoder is not frozen
    assert configure("resume").freeze_encoder is frozen
    assert configure("resume", freeze_encoder=frozen).freeze_encoder is frozen
    with pytest.raises(ValueError, match="freeze_encoder.*weights="):
        configure("resume", freeze_encoder=not frozen)
    with pytest.raises(ValueError, match="architecture conflicts"):
        configure("weights", freeze_encoder=not frozen, dec_layers=99)


@pytest.mark.parametrize("delay,count", [(0, 3), (1, None), (10, 3)])
def test_encoder_schedule(delay, count, tmp_path):
    from dataclasses import replace
    from rfdetr import RFDETRModelModule
    from dataset_fixer.rfdetr_engine import checkpoint_metadata

    run = setup_run(tmp_path, "rectangular")
    plan = dict(freeze_encoder=delay, trainable_encoder_blocks=count)
    options = dict(resize_mode="rectangular", model=dict(pretrain_weights=None, **plan))
    cfg = replace(run.config, backend_options=options)
    variant, mc, opts = rfdetr_configs(run.selection, cfg, run.prepared, {})
    assert cfg.backend_options["model"] == dict(pretrain_weights=None, **plan) and not mc.freeze_encoder
    callback, = opts.pop("native_callbacks")
    tc = rfdetr_train_config(variant, dataset_dir=str(run.prepared.location), dataset_file="yolo", **opts)
    module = RFDETRModelModule(mc, tc, load_encoder_weights=False)
    trainer = SimpleNamespace(current_epoch=0, world_size=1)
    callback.setup(trainer, module, "fit")
    encoder = module.model.backbone[0].encoder
    params = list(encoder.parameters())
    selected = {id(p) for p in (module.model._get_backbone_encoder_layers()[-count:].parameters()
                                if count else params)}
    assert {id(p) for p in params if p.requires_grad} == selected
    optimizer = torch.optim.AdamW([p for p in params if p.requires_grad])
    callback.on_train_start(trainer, module)
    for epoch in sorted({0, max(0, delay - 1), delay, delay + 1}):
        trainer.current_epoch = epoch
        callback.on_train_epoch_start(trainer, module)
        enabled = {id(p) for p in params if p.requires_grad}
        assert enabled == (selected if epoch >= delay else set())
        assert {id(p) for p in optimizer.param_groups[0]["params"]} == selected

    saved = dict(model_name="RFDETRNano", model_config=mc.model_dump(), args={"resize_mode": "rectangular"})
    callback.on_save_checkpoint(trainer, module, saved)
    path = tmp_path / "last.ckpt"
    torch.save(saved, path)
    assert checkpoint_metadata(path)["encoder_schedule"] == callback.plan
    selection = replace(run.selection, resume=path)
    _, _, restored = rfdetr_configs(selection, replace(cfg, backend_options={}), run.prepared, {})
    assert restored["native_callbacks"][0].plan == callback.plan
    with pytest.raises(ValueError, match="weights="):
        rfdetr_configs(selection, replace(cfg, backend_options={"model": {"freeze_encoder": delay + 1}}),
                       run.prepared, {})


@pytest.mark.parametrize("options", [
    {"freeze_encoder": -1}, {"freeze_encoder": 2.5}, {"freeze_encoder": "1"},
    {"trainable_encoder_blocks": True}, {"trainable_encoder_blocks": 0},
    {"freeze_encoder": True, "trainable_encoder_blocks": 3},
])
def test_invalid_encoder_options(options):
    from dataset_fixer.training.rf_encoder import encoder_schedule
    with pytest.raises(ValueError, match="freeze_encoder|trainable_encoder_blocks"):
        encoder_schedule(options, None)


def test_timed_freeze_is_distinct_from_permanent():
    from dataset_fixer.training.rf_encoder import encoder_schedule
    with pytest.raises(ValueError, match="weights="):
        encoder_schedule({"freeze_encoder": True}, {"freeze_encoder": 1, "trainable_encoder_blocks": None})
    callback = encoder_schedule({"freeze_encoder": 1, "trainable_encoder_blocks": 13}, None)
    model = SimpleNamespace(backbone=[SimpleNamespace(encoder=torch.nn.Identity())],
                            _get_backbone_encoder_layers=lambda: torch.nn.ModuleList([torch.nn.Linear(1, 1)]))
    with pytest.raises(ValueError, match="exceeds"):
        callback.setup(SimpleNamespace(world_size=1), SimpleNamespace(model=model), "fit")


@pytest.mark.parametrize("size,flip_idx", [((320, 180), [0, 1, 2]), ((180, 320), [1, 0, 2])])
def test_rectangular_pose_alignment(tmp_path, size, flip_idx):
    """Check actual pixels, landmark identities, visibility and native OKS coordinates."""
    import albumentations as A
    from PIL import ImageDraw
    from rfdetr.config import KeypointTrainConfig
    from dataset_fixer.training.preview import _annotations, _rf_pixels

    row = "0 .5 .5 .8 .8 .25 .25 2 .65 .75 1 0 0 0"
    root = make_yolo_dataset(tmp_path / "pose", task="pose", size=size, names=["animal"],
                             train_rows=[row], val_rows=[row],
                             extra={"kpt_shape": [3, 3], "flip_idx": flip_idx})
    for path in root.rglob("*.jpg"):
        image = Image.new("RGB", size)
        draw = ImageDraw.Draw(image)
        for (x, y), color in zip([(.25, .25), (.65, .75)], ["red", "lime"]):
            # A continuous landmark at x lies between pixel columns x-1 and x.
            cx, cy = round(x * size[0]), round(y * size[1])
            draw.ellipse((cx-6, cy-6, cx+5, cy+5), fill=color)
        image.save(path, quality=100)
    ds = df.Dataset.open(root, progress=False)
    cfg = df.TrainingConfig(resolution=288, device="cpu", batch_size=1, workers=0, epochs=1,
                            output_dir=tmp_path / "run", backend_options=dict(
                                resize_mode="rectangular", model={"pretrain_weights": None}))
    run = SimpleNamespace(dataset=ds, selection=select(ds, type=df.ModelTypes.RFDETR, config=cfg),
                          config=cfg, auxiliary_files={})
    prepared = prepare_data(run)
    aug = [A.HorizontalFlip(p=1)]
    variant, mc, opts = rfdetr_configs(run.selection, cfg, prepared, aug)
    tc = rfdetr_train_config(variant, dataset_dir=str(prepared.location), dataset_file="yolo", **opts)
    assert isinstance(tc, KeypointTrainConfig)
    data = rfdetr_data_module(mc, tc)
    data.setup("fit")
    for native in (data._dataset_train, data._dataset_val, _rf_preview_dataset(run, prepared, aug)):
        tensor, target = native[0]
        pixels = _rf_pixels(tensor)
        height, width = pixels.shape[:2]
        assert (width, height) == ((288, 168) if size[0] == 320 else (168, 288))
        assert target["orig_size"].tolist() == [height, width]
        annotation, = _annotations(target, width, height)
        points = np.array(annotation.keypoints)
        np.testing.assert_array_equal(points[2], [0, 0, 0])
        validation = native is data._dataset_val
        if validation:
            truth, = native.coco.anns.values()
            np.testing.assert_allclose(points.ravel(), truth["keypoints"], atol=.001)
        for i in range(2):
            channel = i if validation else flip_idx[i]
            x, y, visibility = points[i]
            assert visibility == 2 - channel
            yy, xx = np.where(pixels[:, :, channel] > 200)
            np.testing.assert_allclose([x, y], [xx.mean()+.5, yy.mean()+.5], atol=.5)
            px, py = [(.25, .25), (.65, .75)][channel]
            w, h = (288, 162) if size[0] == 320 else (162, 288)
            expected = [(px if validation else 1-px)*w+(width-w)//2, py*h+(height-h)//2]
            np.testing.assert_allclose([x, y], expected, atol=.001)


def test_rectangular_pose_predict(tmp_path):
    from dataset_fixer.training.rf_resize import AspectResize

    path = tmp_path / "pose.png"
    Image.new("RGB", (320, 180)).save(path)
    def predict(image, **kwargs):
        assert image.size == (288, 168)
        return SimpleNamespace(data={"xyxy": np.array([[9, 12, 279, 156]])},
                               xy=np.array([[[72., 43.5], [180., 124.5]]]), keypoint_confidence=[[.8, .9]])

    result, boxes = AspectResize("rectangular", 288, 24).predict(SimpleNamespace(predict=predict), path, .2)
    np.testing.assert_allclose(boxes, [[10, 10, 310, 170]])
    np.testing.assert_allclose(result.xy, [[[80, 45], [200, 135]]])


def test_decoder_encoder_schedules_restore_independently(tmp_path):
    from dataclasses import replace
    run = setup_run(tmp_path, "rectangular")
    options = dict(freeze_decoder=2, trainable_decoder_blocks=1, freeze_encoder=1)
    cfg = replace(run.config, backend_options={"model": options})
    _, mc, opts = rfdetr_configs(run.selection, cfg, run.prepared, {})
    callbacks = opts["native_callbacks"]
    assert [cb.state_key for cb in callbacks] == ["encoder_schedule", "decoder_schedule"]
    assert options["freeze_decoder"] == 2 and "freeze_decoder" not in mc.model_dump()
    saved = dict(model_name="RFDETRNano", model_config=mc.model_dump(), args={"resize_mode": "rectangular"})
    for cb in callbacks:
        cb.on_save_checkpoint(None, None, saved)
    path = tmp_path / "last.ckpt"
    torch.save(saved, path)
    resume = replace(run.selection, resume=path)
    _, _, restored = rfdetr_configs(resume, replace(cfg, backend_options={}), run.prepared, {})
    assert [cb.plan for cb in restored["native_callbacks"]] == [cb.plan for cb in callbacks]
    with pytest.raises(ValueError, match="weights="):
        rfdetr_configs(resume, replace(cfg, backend_options={"model": {"freeze_decoder": 3}}), run.prepared, {})
