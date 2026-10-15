"""One fixed RGB-only coarse/full-frame plus fine/native-crop inference policy."""
from __future__ import annotations

import copy
import re

import cv2
import numpy as np
import torch

from .data import IMAGENET_MEAN, IMAGENET_STD

ROI_POLICY = {"type": "coarse_maxmass_replace", "version": 1,
              "coarse_size": 448, "fine_size": 640, "window_size": 640}
DUAL_ROI_POLICY = {"type": "dual_coarse_maxmass_replace", "version": 2,
                   "coarse_size": 448, "fine_size": 384, "window_size": 384}
# Full FP32 synthetic forward counts; see maxvit-trained-roi448-384-flops.json.
# Native preprocessing is outside these model counts; this is not a latency measurement.
DUAL_ROI_GFLOPS_PASSES = (52.133554752, 37.093523712)
ROI_MANIFEST_SHA256 = "2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329"
_SLIM_WIDTHS = (64, 32, 16, 8, 8)


def validate_roi_policy(policy) -> bool:
    if policy is None:
        return False
    if not any(type(policy) is dict and policy.keys() == recipe.keys()
               and all(type(policy[key]) is type(value) and policy[key] == value
                       for key, value in recipe.items()) for recipe in (ROI_POLICY, DUAL_ROI_POLICY)):
        raise ValueError("Unknown ROI policy; require a fixed supported maxmass replacement recipe")
    return True


def _validate_pair_architecture(saved, size, native_crop):
    if not isinstance(saved, dict):
        raise ValueError("Missing ROI model arguments")
    if saved.get("mean_experts", False) is not False:
        raise ValueError("Trained ROI does not support mean_experts")
    expected = {"encoder": "tu-maxvit_tiny_tf_512.in1k", "decoder": "unet", "size": size,
                "no_forensic_stem": False, "num_experts": 1, "encoder_normalization": True,
                "forensic_fusion": True, "native_crop": native_crop}
    actual = {key: saved.get(key, False) if key == "native_crop" else saved.get(key)
              for key in expected}
    widths = saved.get("decoder_channels")
    if (any(type(actual[key]) is not type(value) or actual[key] != value for key, value in expected.items())
            or not isinstance(widths, (tuple, list)) or tuple(widths) != _SLIM_WIDTHS
            or any(type(width) is not int for width in widths)):
        raise ValueError(f"Unsupported ROI checkpoint: require single-head normalized forensic MaxViT@{size}/slim64")


def roi_enabled(saved: dict) -> bool:
    if not validate_roi_policy(saved.get("roi_policy")):
        return False
    if saved["roi_policy"] == DUAL_ROI_POLICY:
        _validate_pair_architecture(saved, 384, True)
        return True
    expected = {"encoder": "timm-efficientnet-b4", "decoder": "unet", "size": 768,
                "no_forensic_stem": False, "num_experts": 1,
                "encoder_normalization": False, "forensic_fusion": False}
    actual = {key: saved.get(key, default) if key in ("num_experts", "encoder_normalization", "forensic_fusion")
              else saved.get(key) for key, default in expected.items()}
    widths = saved.get("decoder_channels", (256, 128, 64, 32, 16))
    if (any(type(actual[key]) is not type(value) or actual[key] != value for key, value in expected.items())
            or not isinstance(widths, (tuple, list)) or tuple(widths) != (256, 128, 64, 32, 16)
            or any(type(width) is not int for width in widths)):
        raise ValueError("Unsupported ROI checkpoint: require legacy single-head B4@768/full-width UNet")
    return True


def select_roi_window(prob: np.ndarray, window_size: int = 640) -> tuple[int, int, int, int]:
    """Maximum summed native coarse probability; row-major first window wins ties."""
    if (not isinstance(prob, np.ndarray) or prob.ndim != 2 or not prob.size
            or not np.issubdtype(prob.dtype, np.floating) or not np.isfinite(prob).all()):
        raise ValueError("ROI selection requires a nonempty finite 2D probability array")
    if type(window_size) is not int or window_size < 1:
        raise ValueError("ROI window size must be a positive integer")
    height, width = prob.shape
    h, w = min(height, window_size), min(width, window_size)
    integral = cv2.integral(prob, sdepth=cv2.CV_64F)
    sums = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
    top, left = np.unravel_index(sums.argmax(), sums.shape)
    return int(top), int(left), h, w


def _validate_rgb(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("ROI inference requires a nonempty native uint8 RGB image")


def _forward_native(model, image, size, device, amp_dtype, channels_last):
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    if channels_last:
        tensor = tensor.to(memory_format=torch.channels_last)
    with torch.autocast(device_type=str(device).split(":")[0], dtype=amp_dtype,
                        enabled=str(device).startswith("cuda")):
        logits, cls = model(tensor)
    logits, cls = logits.float(), cls.float()
    if not torch.isfinite(logits).all() or not torch.isfinite(cls).all():
        raise ValueError("Non-finite ROI model mask/class output")
    probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
    native = cv2.resize(probability, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    cls_prob = float(torch.sigmoid(cls.flatten())[0].item())
    if not np.isfinite(native).all() or not np.isfinite(cls_prob):
        raise ValueError("Non-finite ROI native probability/class output")
    return native, cls_prob


@torch.no_grad()
def infer_native_roi(model, rgb: np.ndarray, device: str, amp_dtype: torch.dtype,
                     channels_last: bool) -> tuple[np.ndarray, float]:
    """Exactly two model calls; retain coarse probabilities outside one native crop."""
    _validate_rgb(rgb)
    model.eval()
    coarse, cls_prob = _forward_native(model, rgb, 448, device, amp_dtype, channels_last)
    top, left, h, w = select_roi_window(coarse)
    fine, _ = _forward_native(model, rgb[top:top+h, left:left+w], 640, device, amp_dtype, channels_last)
    coarse[top:top+h, left:left+w] = fine
    return coarse, cls_prob


@torch.no_grad()
def infer_native_roi_pair(coarse_model, fine_model, rgb: np.ndarray, device: str,
                          amp_dtype: torch.dtype, channels_last: bool) -> tuple[np.ndarray, float]:
    """A448 selects one native384 crop for B384; only A supplies the global gate."""
    _validate_rgb(rgb)
    coarse_model.eval()
    fine_model.eval()
    coarse, cls_prob = _forward_native(coarse_model, rgb, 448, device, amp_dtype, channels_last)
    top, left, h, w = select_roi_window(coarse, window_size=384)
    fine, _ = _forward_native(fine_model, rgb[top:top+h, left:left+w], 384, device, amp_dtype, channels_last)
    coarse[top:top+h, left:left+w] = fine
    return coarse, cls_prob


def _validate_training_recipe(saved, initialization=None):
    if (saved.get("epochs") != 6 or type(saved.get("epochs")) is not int
            or saved.get("prepared_index") is not True or saved.get("native_val") is not True
            or saved.get("limit_train") or saved.get("limit_val")
            or saved.get("positive_only_dice") is not True or saved.get("v5_core_loss", False) is not False):
        raise ValueError("Trained ROI requires the fixed six-epoch positive-Dice prepared/native recipe")
    if saved.get("roi_warm_start", False) is True:
        expected = dict(recipe="maxvit576_ema_to_roi", parent_epochs=16, source_state="ema",
            source_size=576, target_size=saved.get("size"), resized_bias_tables=22,
            manifest_sha256=ROI_MANIFEST_SHA256,
            validation_semantics="geometry_changed_no_parent_AIC_replay")
        if (saved.get("encoder_weights") != "none" or not isinstance(initialization, dict)
                or saved.get("size") not in (448, 384)
                or any(type(initialization.get(key)) is not type(value) or initialization[key] != value
                       for key, value in expected.items())
                or type(initialization.get("parent_epoch")) is not int
                or not 1 <= initialization["parent_epoch"] <= 16
                or not isinstance(initialization.get("parent_checkpoint_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", initialization["parent_checkpoint_sha256"])):
            raise ValueError("ROI warm recipe requires the completed MaxViT576 EMA conversion provenance")
    elif (saved.get("roi_warm_start", False) is not False or initialization is not None
            or saved.get("encoder_weights") != "imagenet" or saved.get("init_from")
            or saved.get("init_from_ema", False)):
        raise ValueError("Cold ROI requires ImageNet without a warm initializer")


def _validate_best(best):
    if not isinstance(best, dict):
        raise ValueError("Invalid ROI validation policy")
    for key in ("aic", "threshold", "cls_threshold", "min_area"):
        value = best.get(key)
        if (type(value) not in (float, int) or not np.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"Invalid ROI validation policy: {key}")
    if "threshold_expert0" in best or "threshold_expert1" in best:
        raise ValueError("ROI requires a single mask threshold")


def _validate_coarse_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Missing ROI coarse payload")
    saved = payload.get("args")
    if not isinstance(saved, dict):
        raise ValueError("Missing ROI coarse arguments")
    _validate_pair_architecture(saved, 448, False)
    _validate_training_recipe(saved, payload.get("initialization"))
    epoch = payload.get("epoch_anchor")
    if (saved.get("roi_policy") is not None or payload.get("posthoc")
            or payload.get("completed_epochs") != 6 or type(payload.get("completed_epochs")) is not int
            or type(epoch) is not int or not 1 <= epoch <= 6
            or payload.get("manifest_sha256") != ROI_MANIFEST_SHA256
            or not isinstance(payload.get("source_checkpoint_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", payload["source_checkpoint_sha256"])
            or payload.get("amp_dtype") not in ("float16", "bfloat16") or payload.get("ema") is not None):
        raise ValueError("Invalid ROI coarse provenance/completion/precision")
    _validate_best(payload.get("best"))
    state = payload.get("model")
    if (not isinstance(state, dict) or not state
            or any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
                   or value.layout != torch.strided or value.device.type != "cpu"
                   or not torch.isfinite(value).all().item() for key, value in state.items())):
        raise ValueError("ROI coarse state must contain finite CPU tensors")


def create_roi_coarse_payload(parent: dict, history: list, sourceSHA: str) -> dict:
    """Embed the completed A run's selected EMA once, independently of its source file."""
    saved, epoch, best = parent.get("args", {}), parent.get("epoch"), parent.get("best")
    _validate_pair_architecture(saved, 448, False)
    _validate_training_recipe(saved, parent.get("initialization"))
    _validate_best(best)
    if (parent.get("posthoc") or saved.get("roi_policy") is not None
            or not isinstance(history, list) or len(history) != 6
            or any(not isinstance(row, dict) or type(row.get("epoch")) is not int
                   or row["epoch"] != i or type(row.get("aic")) not in (int, float)
                   or not np.isfinite(row["aic"]) or not 0 <= row["aic"] <= 1
                   for i, row in enumerate(history, 1))
            or type(epoch) is not int or not 1 <= epoch <= 6
            or max(history, key=lambda row: row["aic"])["epoch"] != epoch
            or best["aic"] != history[epoch - 1]["aic"]):
        raise ValueError("ROI coarse parent must be the completed six-epoch run's actual best")
    state = parent.get("ema")
    if not isinstance(state, dict) or not state:
        raise ValueError("ROI coarse parent requires selected EMA weights")
    # Validate before allocating a second copy of the whole model.
    payload = dict(args=copy.deepcopy(saved), model=state, ema=None, best=copy.deepcopy(best),
        epoch_anchor=epoch, manifest_sha256=parent.get("manifest_sha256"),
        source_checkpoint_sha256=sourceSHA, completed_epochs=6,
        amp_dtype=parent.get("amp_dtype", "float16"))
    if saved.get("roi_warm_start", False):
        payload["initialization"] = copy.deepcopy(parent["initialization"])
    _validate_coarse_payload(payload)
    payload["model"] = {key: value.detach().cpu().clone() for key, value in state.items()}
    return payload


def validate_roi_bundle(checkpoint: dict) -> dict | None:
    """Validate fixed dual-model metadata before saving or building either model."""
    saved = checkpoint.get("args", {})
    enabled = roi_enabled(saved)
    dual = enabled and saved["roi_policy"] == DUAL_ROI_POLICY
    payload = checkpoint.get("roi_coarse")
    if not dual:
        if "roi_coarse" in checkpoint:
            raise ValueError("ROI coarse payload requires the fixed dual ROI policy")
        return None
    _validate_training_recipe(saved, checkpoint.get("initialization"))
    if checkpoint.get("manifest_sha256") != ROI_MANIFEST_SHA256:
        raise ValueError("ROI bundle requires the exact fixed manifest")
    _validate_coarse_payload(payload)
    if saved.get("roi_warm_start", False) != payload["args"].get("roi_warm_start", False):
        raise ValueError("ROI coarse/fine warm recipes must agree")
    if saved.get("roi_warm_start", False):
        if (checkpoint["initialization"]["parent_checkpoint_sha256"]
                != payload["initialization"]["parent_checkpoint_sha256"]):
            raise ValueError("ROI coarse/fine must initialize from the same completed MaxViT576 EMA")
    if checkpoint.get("amp_dtype", "float16") != payload["amp_dtype"]:
        raise ValueError("ROI coarse/fine inference precision must agree")
    return payload


def load_roi_coarse(payload: dict, device: str):
    """Load frozen A offline as a separate object, without changing training's CPU RNG."""
    _validate_coarse_payload(payload)
    from .model import build_model
    with torch.random.fork_rng(devices=[]):
        model = build_model(encoder="tu-maxvit_tiny_tf_512.in1k", decoder="unet", encoder_weights=None,
            use_forensic_stem=True, decoder_channels=_SLIM_WIDTHS, num_experts=1,
            encoder_normalization=True, forensic_fusion=True, img_size=448)
    model.load_state_dict(payload["model"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    return model.to(memory_format=torch.channels_last) if payload["args"].get("channels_last") else model
