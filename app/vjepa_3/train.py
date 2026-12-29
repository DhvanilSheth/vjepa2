# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

import copy
import gc
import random
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from app.vjepa_3.change import resolve_target_weights, weighted_error
from app.vjepa_3.diagnostics import gaussian_floor, isotropy_report
from app.vjepa_3.masks import build_mask_collator
from app.vjepa_3.models.utils.masks_dist import compute_mask_distance
from app.vjepa_3.models.utils.modules import Lambda_LinearWarmupHold
from app.vjepa_3.data import init_timed_data
from app.vjepa_3.intervals import resolve_interval_settings, timing_summary
from app.vjepa_3.pretrained import load_pretrained_encoder
from app.vjepa_3.anchor import anchor_distance
from app.vjepa_3.canonical import (
    canonical_encoder_loss,
    canonical_features,
    clip_kinds,
    instant_tokens,
)
from app.vjepa_3.regularizers import gather_reg_tokens, resolve_regularizer
from app.vjepa_3.transforms import make_transforms
from app.vjepa_3.utils import (
    NEW_ENCODER_PARAM_TAG,
    init_opt,
    init_video_model,
    lambda_warmup_iters,
    load_checkpoint,
    normalize_nested,
)
from src.datasets.data_manager import init_data
from src.masks.utils import apply_masks
from src.utils.distributed import init_distributed
from src.utils.logging import AverageMeter, CSVLogger, get_logger, gpu_timer
from torch.nn.parallel import DistributedDataParallel


log_timings = True
log_freq = 10
CHECKPOINT_FREQ = 1
GARBAGE_COLLECT_ITR_FREQ = 50
MAX_REPEAT_COUNTS = 10

_GLOBAL_SEED = 0
random.seed(_GLOBAL_SEED)
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True


logger = get_logger(__name__, force=True)


def main(args, resume_preempt=False):
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    folder = args.get("folder")
    cfgs_meta = args.get("meta")
    load_model = cfgs_meta.get("load_checkpoint") or resume_preempt
    r_file = cfgs_meta.get("read_checkpoint", None)
    seed = cfgs_meta.get("seed", _GLOBAL_SEED)
    save_every_freq = cfgs_meta.get("save_every_freq", -1)
    skip_batches = cfgs_meta.get("skip_batches", -1)
    use_sdpa = cfgs_meta.get("use_sdpa", False)
    sync_gc = cfgs_meta.get("sync_gc", False)
    # -- V-JEPA 3: every N iterations, log how close the target-encoder
    #    features are to an isotropic Gaussian (app/vjepa_3/diagnostics.py).
    #    Measurement only -- it never touches the loss.  0 = off, in which
    #    case the training loop below is unchanged.
    sigreg_diag_freq = cfgs_meta.get("sigreg_diag_freq", 0)
    # -- V-JEPA 3: start the ENCODER from a released V-JEPA 2.1 file (or any
    #    v3 checkpoint) instead of from random weights.  The predictor still
    #    starts untrained -- see app/vjepa_3/pretrained.py for why, and
    #    freeze_encoder_iters / encoder_lr_scale below for the guards.
    #    null => from scratch, unchanged.  A `latest.pth.tar` in the run
    #    folder still wins: resuming overrides this.
    pretrained_encoder = cfgs_meta.get("pretrained_encoder", None)
    pretrained_encoder_key = cfgs_meta.get("pretrained_encoder_key", "ema_encoder")
    logger.info(f"LD_PRELOAD: {os.environ.get('LD_PRELOAD')}")
    which_dtype = cfgs_meta.get("dtype")
    logger.info(f"{which_dtype=}")
    if which_dtype.lower() == "bfloat16":
        dtype = torch.bfloat16
        mixed_precision = True
    elif which_dtype.lower() == "float16":
        dtype = torch.float16
        mixed_precision = True
    else:
        dtype = torch.float32
        mixed_precision = False

    # -- MASK
    cfgs_mask = args.get("mask")

    # -- MODEL
    cfgs_model = args.get("model")
    compile_model = cfgs_model.get("compile_model", False)
    use_activation_checkpointing = cfgs_model.get("use_activation_checkpointing", False)
    model_name = cfgs_model.get("model_name")
    pred_depth = cfgs_model.get("pred_depth")
    pred_num_heads = cfgs_model.get("pred_num_heads", None)
    pred_embed_dim = cfgs_model.get("pred_embed_dim")
    uniform_power = cfgs_model.get("uniform_power", False)
    use_mask_tokens = cfgs_model.get("use_mask_tokens", False)
    zero_init_mask_tokens = cfgs_model.get("zero_init_mask_tokens", True)
    use_rope = cfgs_model.get("use_rope", False)
    use_silu = cfgs_model.get("use_silu", False)
    use_pred_silu = cfgs_model.get("use_pred_silu", False)
    wide_silu = cfgs_model.get("wide_silu", True)
    is_causal = cfgs_model.get("is_causal", False)
    pred_is_causal = cfgs_model.get("pred_is_causal", False)
    init_type = cfgs_model.get("init_type", "default")
    img_temporal_dim_size = cfgs_model.get("img_temporal_dim_size", None)
    n_registers = cfgs_model.get("n_registers", 0)
    has_cls_first = cfgs_model.get("has_cls_first", False)
    interpolate_rope = cfgs_model.get("interpolate_rope", False)
    # -- V-JEPA 3 RoPE frequency control.  A key added to the yaml does
    #    NOTHING until it is read here -- every model __init__ downstream
    #    ends in **kwargs and swallows unknown names silently.
    rope_theta = cfgs_model.get("rope_theta", 10000.0)
    rope_temporal_scale = cfgs_model.get("rope_temporal_scale", 1.0)
    # -- V-JEPA 3 Cayley-STRING.  Encoder and predictor are flagged
    #    separately: the predictor's RoPE runs in a different positional
    #    regime (no T/H/W, re-sorted tokens), so it is ablated on its own.
    use_string = cfgs_model.get("use_string", False)
    use_string_predictor = cfgs_model.get("use_string_predictor", False)
    string_share_across_layers = cfgs_model.get("string_share_across_layers", False)
    string_init_std = cfgs_model.get("string_init_std", 0.0)
    # -- V-JEPA 3 FFN and norm variants.  null => V-JEPA 2.1 behaviour
    #    (GELU MLP unless use_silu, LayerNorm everywhere).  See
    #    models/utils/ffn.py and models/utils/norms.py.
    ffn_type = cfgs_model.get("ffn_type", None)
    pred_ffn_type = cfgs_model.get("pred_ffn_type", None)
    norm_type = cfgs_model.get("norm_type", None)
    norm_out_type = cfgs_model.get("norm_out_type", None)
    # -- V-JEPA 3 (G1) time as an input (models/utils/timing.py).  Both
    #    switches off => frame times are neither loaded into nor read by the
    #    models: V-JEPA 2.1.
    time_positions = cfgs_model.get("time_positions", False)
    interval_embedding = cfgs_model.get("interval_embedding", False)
    time_unit_s = cfgs_model.get("time_unit_s", 0.5333)
    lambda_value_img = cfgs_model.get("lambda_value_img", 0.0)
    lambda_value_vid = cfgs_model.get("lambda_value_vid", 0.0)
    n_registers_predictor = cfgs_model.get("n_registers_predictor", 0)
    lambda_progressive = cfgs_model.get("lambda_progressive", True)
    normalize_predictor = cfgs_model.get("normalize_predictor", False)
    modality_embedding = cfgs_model.get("modality_embedding", False)
    levels_predictor = cfgs_model.get("levels_predictor", 4)
    # -- V-JEPA 3: encoder width, keyed by the factory names in
    #    app/vjepa_3/models/vision_transformer.py.  Consumed at :591 as the
    #    default arg of forward_target(embed_dim=...).
    #
    #    In V-JEPA 2.1 this was an if/elif chain covering ONLY vit_large,
    #    vit_giant_xformers and vit_gigantic_xformers, whose `else` branch
    #    merely print()ed -- leaving embed_dim_encoder unbound and raising
    #    NameError at :591.  That is why the shipped
    #    configs/train_2_1/vitb16/*.yaml (model_name: vit_base) cannot train.
    #    V-JEPA 3 covers every factory and fails loudly on an unknown name.
    EMBED_DIM_BY_MODEL_NAME = {
        "vit_synthetic": 1,
        "vit_tiny": 192,
        "vit_small": 384,
        "vit_base": 768,
        "vit_large": 1024,
        "vit_large_rope": 1024,
        "vit_huge": 1280,
        "vit_huge_rope": 1280,
        "vit_giant": 1408,
        "vit_giant_rope": 1408,
        "vit_giant_xformers": 1408,
        "vit_giant_xformers_rope": 1408,
        "vit_gigantic": 1664,
        "vit_gigantic_xformers": 1664,
    }
    if model_name not in EMBED_DIM_BY_MODEL_NAME:
        raise ValueError(
            f"Unrecognized model_name {model_name!r}. "
            f"Known: {sorted(EMBED_DIM_BY_MODEL_NAME)}. "
            "Add it to EMBED_DIM_BY_MODEL_NAME (and to "
            "app/vjepa_3/models/vision_transformer.py) before using it."
        )
    embed_dim_encoder = EMBED_DIM_BY_MODEL_NAME[model_name]

    # -- DATA
    cfgs_data = args.get("data")
    dataset_type = cfgs_data.get("dataset_type", "videodataset")
    dataset_paths = cfgs_data.get("datasets", [])
    datasets_weights = cfgs_data.get("datasets_weights")
    dataset_fpcs = cfgs_data.get("dataset_fpcs")
    max_num_frames = max(dataset_fpcs)
    batch_size = cfgs_data.get("batch_size")
    tubelet_size = cfgs_data.get("tubelet_size")
    fps = cfgs_data.get("fps")
    crop_size = cfgs_data.get("crop_size", 224)
    patch_size = cfgs_data.get("patch_size")
    grid_size = crop_size // patch_size
    pin_mem = cfgs_data.get("pin_mem", False)
    num_workers = cfgs_data.get("num_workers", 1)
    # -- V-JEPA 3: V-JEPA 2.1 never read this key, so its loader respawned
    #    every worker each time the data ran out (about 110 s per refill on
    #    the proxy recipe, 19 times a run).  Default False = that behaviour.
    #    The eight ladder runs of Nov 2026 all ran with it False whatever
    #    their yaml said; keep it False for any arm compared with them, since
    #    kept-alive workers draw a different augmentation and mask stream.
    persistent_workers = cfgs_data.get("persistent_workers", False)
    # -- V-JEPA 3 (G1): which frames make a clip, and whether their times
    #    travel with it (app/vjepa_3/intervals.py).  None => 2.1's loader.
    interval_settings = resolve_interval_settings(cfgs_data)
    models_take_times = bool(time_positions or interval_embedding)
    if models_take_times and interval_settings is None:
        raise ValueError(
            "model.time_positions / model.interval_embedding need the time of every frame: "
            "set data.interval_sampling to 'reference' or 'varied'"
        )

    # -- IMG DATA
    cfgs_img_data = args.get("img_data")
    img_rank_ratio = 0.25
    img_mask = None
    if cfgs_img_data is not None:
        img_dataset_type = cfgs_img_data.get("dataset_type", "imagenet")
        img_dataset_paths = cfgs_img_data.get("datasets", [])
        img_dataset_weights = cfgs_img_data.get("datasets_weights", [])
        img_dataset_fpcs = cfgs_img_data.get("dataset_fpcs")
        img_dataset_batch_size = cfgs_img_data.get("batch_size")
        img_rank_ratio = cfgs_img_data.get("rank_ratio", img_rank_ratio)
        img_num_workers = cfgs_img_data.get("num_workers", num_workers)

        img_mask = args.get("img_mask", img_mask)

    # -- DATA AUGS
    cfgs_data_aug = args.get("data_aug")
    ar_range = cfgs_data_aug.get("random_resize_aspect_ratio", [3 / 4, 4 / 3])
    rr_scale = cfgs_data_aug.get("random_resize_scale", [0.3, 1.0])
    motion_shift = cfgs_data_aug.get("motion_shift", False)
    reprob = cfgs_data_aug.get("reprob", 0.0)
    use_aa = cfgs_data_aug.get("auto_augment", False)

    # -- LOSS
    cfgs_loss = args.get("loss")
    loss_exp = cfgs_loss.get("loss_exp")
    shift_by_n = cfgs_loss.get("shift_by_n")
    predict_all = cfgs_loss.get("predict_all", True)
    weight_distance_loss = cfgs_loss.get("weight_distance_loss", False)
    offset_context_loss = cfgs_loss.get("offset_context_loss", False)
    # -- V-JEPA 3: optional regulariser on the context encoder's output tokens
    #    (app/vjepa_3/regularizers.py).  reg_type: null | sigreg | visreg.
    #    null => the loss is V-JEPA 2.1's, unchanged.
    regularizer, reg_weight = resolve_regularizer(
        cfgs_loss.get("reg_type", None),
        cfgs_loss.get("reg_weight", 0.0),
        num_slices=cfgs_loss.get("reg_num_slices", 1024),
    )
    reg_max_tokens = cfgs_loss.get("reg_max_tokens", 4096)
    # -- V-JEPA 3 (G1): anchor to the encoder the run started from.  On clips
    #    sampled the way V-JEPA 2.1 samples them, the encoder's output is held
    #    to that of a frozen copy of its initial weights.  A released ViT-B
    #    was distilled from ViT-G; continuing it with its own EMA as teacher
    #    lets it slide (68.9 -> 66.0 on DAVIS in 9,000 iterations).  0 = off.
    anchor_weight = float(cfgs_loss.get("anchor_weight", 0.0) or 0.0)
    if anchor_weight < 0:
        raise ValueError(f"loss.anchor_weight must be >= 0, got {anchor_weight}")
    # -- V-JEPA 3 (G1b): targets at a fixed interval in seconds
    #    (app/vjepa_3/canonical.py).  The target of a token is the feature a
    #    frozen copy of the initial encoder gives the token's canonical pair:
    #    its first frame and the frame `data.canonical_interval_s` later.
    #    canonical_encoder_weight adds the term that holds a linear map of the
    #    encoder's own output to that target.  False / 0 = G1 as it is.
    #    canonical_instant: a token whose two frames are the same frame (the
    #    input per-frame evaluation feeds) gets the frozen encoder's feature
    #    of that one frame, not of the canonical pair.  False = w11 as run.
    canonical_targets = bool(cfgs_loss.get("canonical_targets", False))
    canonical_encoder_weight = float(cfgs_loss.get("canonical_encoder_weight", 0.0) or 0.0)
    canonical_instant = cfgs_loss.get("canonical_instant", False)
    if canonical_instant is None:
        canonical_instant = False
    if not isinstance(canonical_instant, bool):
        raise ValueError(f"loss.canonical_instant must be true or false, got {canonical_instant!r}")
    if canonical_instant and not canonical_targets:
        raise ValueError("loss.canonical_instant needs loss.canonical_targets: true")
    canonical_interval_s, canonical_anchor = None, "first"
    if canonical_encoder_weight < 0:
        raise ValueError(
            f"loss.canonical_encoder_weight must be >= 0, got {canonical_encoder_weight}"
        )
    if canonical_encoder_weight > 0 and not canonical_targets:
        raise ValueError("loss.canonical_encoder_weight needs loss.canonical_targets: true")
    if canonical_targets:
        problems = [
            message
            for wrong, message in (
                (interval_settings is None, "data.interval_sampling 'reference' or 'varied'"),
                (pretrained_encoder is None, "meta.pretrained_encoder (it is the teacher)"),
                (tubelet_size != 2, "data.tubelet_size 2 (a canonical pair is one token)"),
                (has_cls_first, "model.has_cls_first false"),
                (cfgs_img_data is not None, "no img_data"),
                (motion_shift, "data_aug.motion_shift false (one crop for a clip and its canonical frames)"),
            )
            if wrong
        ]
        if problems:
            raise ValueError("loss.canonical_targets needs: " + "; ".join(problems))
        interval_settings = resolve_interval_settings(cfgs_data, canonical=True)
        canonical_interval_s = interval_settings["canonical_s"]
        #    canonical_anchor "last": the pair ends at the token's last frame,
        #    and shows nothing that comes after it.
        canonical_anchor = interval_settings["canonical_anchor"]
    elif interval_settings is not None and interval_settings["canonical_anchor"] != "first":
        raise ValueError("data.canonical_anchor 'last' needs loss.canonical_targets")
    # -- V-JEPA 3: clock rescaling (app/vjepa_3/intervals.py) changes which
    #    frame is a token's target according to the time the clip reports.
    #    A model that is not given the times could not know which.
    if interval_settings is not None and interval_settings["p_clock"] > 0:
        if not (canonical_targets and models_take_times):
            raise ValueError(
                "data.interval_p_clock needs loss.canonical_targets and a model that takes "
                "frame times (model.time_positions / model.interval_embedding)"
            )
    # -- V-JEPA 3: signed spacing (app/vjepa_3/intervals.py) shows some free
    #    clips backward with their true, decreasing times.  Only the times
    #    tell such a clip from a scene that moves the other way.
    log_reversed = interval_settings is not None and interval_settings["p_reverse"] > 0
    if log_reversed and not models_take_times:
        raise ValueError(
            "data.interval_p_reverse needs a model that takes frame times "
            "(model.time_positions / model.interval_embedding)"
        )

    # -- OPTIMIZATION
    cfgs_opt = args.get("optimization")
    is_anneal = cfgs_opt.get("is_anneal", False)
    anneal_ckpt = cfgs_opt.get("anneal_ckpt", None)
    if is_anneal and anneal_ckpt is None:
        raise ValueError("Must specify anneal_ckpt if is_anneal is True")
    resume_anneal = cfgs_opt.get("resume_anneal", False) or (
        is_anneal and resume_preempt
    )
    ipe = cfgs_opt.get("ipe", None)
    ipe_scale = cfgs_opt.get("ipe_scale", 1.0)
    wd = float(cfgs_opt.get("weight_decay"))
    final_wd = float(cfgs_opt.get("final_weight_decay"))
    num_epochs = cfgs_opt.get("epochs")
    # -- V-JEPA 3: warm-up of the context ("dense") loss weight, as two
    #    FRACTIONS of the run: [start, end].  V-JEPA 2.1 hard-codes iterations
    #    15,000 -> 30,000 (modules.py: Lambda_LinearWarmupHold), which is 5% ->
    #    10% of its 300,000-iteration recipe.  On a short run those absolute
    #    numbers land late or never: a 30,000-iteration run reaches full
    #    weight only on its last step.  null => the 2.1 iterations, unchanged.
    lambda_warmup_frac = cfgs_opt.get("lambda_warmup_frac", None)
    warmup = cfgs_opt.get("warmup")
    start_lr = cfgs_opt.get("start_lr")
    lr = cfgs_opt.get("lr")
    final_lr = cfgs_opt.get("final_lr")
    ema = cfgs_opt.get("ema")
    use_radamw = cfgs_opt.get("use_radamw", False)
    betas = cfgs_opt.get("betas", (0.9, 0.999))
    eps = cfgs_opt.get("eps", 1.0e-8)
    loss_reg_std_mult = cfgs_opt.get("loss_reg_std_mult", None)
    loss_reg_num_tracking_steps = cfgs_opt.get("loss_reg_num_tracking_steps", 300)
    loss_reg_min_epoch = cfgs_opt.get("loss_reg_min_epoch", 50)
    if loss_reg_std_mult is not None:
        logger.info("Loss regulation activated")
    # -- V-JEPA 3 (all three default to V-JEPA 2.1's behaviour):
    #    clip_grad: max global gradient norm over encoder + predictor; null =
    #      no clipping, as in 2.1.
    #    freeze_encoder_iters: the encoder takes no optimizer step for this
    #      many iterations.  For a warm start: the untrained predictor learns
    #      against the pretrained encoder before it is allowed to change it.
    #    encoder_lr_scale: the encoder's learning rate as a multiple of the
    #      schedule's (the predictor always gets the schedule's value).
    clip_grad = cfgs_opt.get("clip_grad", None)
    freeze_encoder_iters = int(cfgs_opt.get("freeze_encoder_iters", 0) or 0)
    encoder_lr_scale = float(cfgs_opt.get("encoder_lr_scale", 1.0))
    if clip_grad is not None and float(clip_grad) <= 0:
        raise ValueError(f"optimization.clip_grad must be > 0 or null, got {clip_grad}")
    if freeze_encoder_iters < 0 or encoder_lr_scale <= 0:
        raise ValueError(
            "optimization.freeze_encoder_iters must be >= 0 and encoder_lr_scale > 0, "
            f"got {freeze_encoder_iters} and {encoder_lr_scale}"
        )
    # ----------------------------------------------------------------------- #

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    # -- init torch distributed backend
    world_size, rank = init_distributed()
    data_world_size, data_rank = world_size, rank
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    img_world_size = 0

    # make adjustments to batch size for image data
    model_fpcs = dataset_fpcs
    model_cfgs_mask = cfgs_mask
    model_tubelet_size = tubelet_size
    if cfgs_img_data is not None:
        img_world_size = int(world_size * img_rank_ratio)
        num_video_ranks = world_size - img_world_size
        # -- V-JEPA 3: V-JEPA 2.1 hit `% img_world_size` below with
        #    img_world_size == 0 (ZeroDivisionError) on a single GPU, and with
        #    img_rank_ratio = 1.0 the same for num_video_ranks.  Images and
        #    video are trained on DISJOINT ranks, so joint training needs at
        #    least one rank of each.
        if img_world_size == 0 or num_video_ranks == 0:
            raise ValueError(
                f"img_data is set, but world_size={world_size} with "
                f"rank_ratio={img_rank_ratio} gives {img_world_size} image "
                f"rank(s) and {num_video_ranks} video rank(s). Joint "
                "image+video training needs at least one of each (>= 2 GPUs). "
                "On a single GPU, remove the img_data / img_mask sections "
                "(see configs/train_3/proxy/base-1gpu.yaml)."
            )
        img_total_batch_size = img_dataset_batch_size * world_size
        video_total_batch_size = batch_size * world_size

        if img_total_batch_size % img_world_size != 0:
            raise ValueError(
                f"img_total_batch_size ({img_total_batch_size}) must be divisible by num_img_ranks ({img_world_size})"
            )
        if video_total_batch_size % num_video_ranks != 0:
            raise ValueError(
                f"video_total_batch_size ({video_total_batch_size}) must be divisible by num_video_ranks ({num_video_ranks})"
            )

        # img_dataset_batch_size = img_total_batch_size // img_world_size
        batch_size = video_total_batch_size // num_video_ranks

        if rank < int(world_size * img_rank_ratio):
            crop_size = cfgs_img_data.get("crop_size", 512)
            grid_size = crop_size // patch_size

        if rank < int(world_size * img_rank_ratio):
            logger.info(
                f"On rank {rank}, updating dataset with dataset type {img_dataset_type}"
            )
            if img_temporal_dim_size is not None:
                if img_dataset_fpcs[0] != 1:
                    raise NotImplementedError(
                        "Image loader only supports 1 frame per clip with img_temporal_dim_size=1"
                    )
                tubelet_size = 1
            else:
                tubelet_size = tubelet_size

            dataset_type = img_dataset_type
            dataset_paths = img_dataset_paths
            datasets_weights = img_dataset_weights
            dataset_fpcs = img_dataset_fpcs
            batch_size = img_dataset_batch_size
            num_workers = img_num_workers
            if img_mask is not None:
                logger.info("Using image mask")
                cfgs_mask = img_mask

            data_rank = rank
            data_world_size = img_world_size
            lambda_value = lambda_value_img  # We select a different lambda value depending on video vs. image
        else:
            data_rank = rank - img_world_size
            data_world_size = world_size - img_world_size
            lambda_value = lambda_value_vid  # We select a different lambda value depending on video vs. image

        logger.info(
            f"For rank {rank} with world size {world_size}, "
            f"we have total image batch size {img_total_batch_size}, total video batch size {video_total_batch_size}, "
            f"image ranks: {img_world_size}, video ranks: {num_video_ranks}, "
            f"using the following params: "
            f"dataset_type: {dataset_type}, "
            f"dataset_paths: {dataset_paths}, "
            f"datasets_weights: {datasets_weights}, "
            f"dataset_fpcs: {dataset_fpcs}, "
            f"batch_size: {batch_size}, "
            f"num_workers: {num_workers}, "
            f"data_rank: {data_rank}, "
            f"data_world_size: {data_world_size}"
            f"lambda_value for the context loss: {lambda_value}"
        )
    else:
        lambda_value = lambda_value_vid

    # -- set device
    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f"log_r{rank}.csv")
    latest_file = "latest.pth.tar"
    latest_path = os.path.join(folder, latest_file)

    load_path = None
    if load_model:
        if is_anneal:
            if os.path.exists(latest_path) and resume_anneal:
                load_path = latest_path
            else:
                load_path = anneal_ckpt
                resume_anneal = False
        else:
            load_path = r_file if r_file is not None else latest_path
        if not os.path.exists(load_path):
            load_path = None
            load_model = False

    # -- make csv_logger
    csv_logger = CSVLogger(
        log_file,
        ("%d", "epoch"),
        ("%d", "itr"),
        ("%.5f", "loss"),
        ("%d", "iter-time(ms)"),
        ("%d", "gpu-time(ms)"),
        ("%d", "dataload-time(ms)"),
    )
    # -- V-JEPA 3: a separate file, because CSVLogger's columns are fixed at
    #    construction and log_r*.csv is parsed by existing tooling.  Rank 0
    #    only: one reading per step is enough, and it keeps the other ranks'
    #    step time untouched.
    diag_logger = None
    if sigreg_diag_freq > 0 and rank == 0:
        diag_logger = CSVLogger(
            os.path.join(folder, f"diag_r{rank}.csv"),
            ("%d", "epoch"),
            ("%d", "itr"),
            ("%.5f", "sigreg_raw"),
            ("%.5f", "sigreg_std"),
            ("%d", "n_tokens"),
        )

    # -- V-JEPA 3: with a regulariser on, `loss` in log_r*.csv is the total
    #    that is optimised.  This file keeps the two parts apart, every
    #    iteration, so the prediction loss stays comparable with other arms.
    # -- V-JEPA 3: with `target_weight` on a mask entry, the collator sends one
    #    weight per hidden token of that mask (app/vjepa_3/change.py).  This
    #    file records how much weight there was to learn from, every iteration.
    target_weight_settings = resolve_target_weights(cfgs_mask, has_cls_first)
    weight_logger = None
    if any(target_weight_settings) and rank == 0:
        weight_logger = CSVLogger(
            os.path.join(folder, f"weight_r{rank}.csv"),
            ("%d", "epoch"),
            ("%d", "itr"),
            ("%.4f", "weight_mean"),
            ("%.4f", "share_above_half"),
        )

    # -- V-JEPA 3 (G1): what the interval sampler actually drew, every
    #    iteration, so a run can be checked against its settings.
    timing_logger = None
    if interval_settings is not None and rank == 0:
        timing_logger = CSVLogger(
            os.path.join(folder, f"timing_r{rank}.csv"),
            ("%d", "epoch"),
            ("%d", "itr"),
            ("%.4f", "pair_interval_s"),
            ("%.4f", "token_spacing_s"),
            ("%.3f", "share_static"),
            # -- with clips shown backward the two means above cancel; these
            #    columns exist only in such a run (data.interval_p_reverse)
            *(
                [("%.4f", "pair_interval_abs_s"), ("%.4f", "token_spacing_abs_s"), ("%.3f", "share_reversed")]
                if log_reversed
                else []
            ),
        )

    anchor_logger = None
    if anchor_weight > 0 and rank == 0:
        anchor_logger = CSVLogger(
            os.path.join(folder, f"anchor_r{rank}.csv"),
            ("%d", "epoch"),
            ("%d", "itr"),
            ("%.4e", "loss_anchor"),
            ("%.3f", "share_anchored"),
        )

    canonical_logger = None
    if canonical_targets and rank == 0:
        canonical_logger = CSVLogger(
            os.path.join(folder, f"canonical_r{rank}.csv"),
            ("%d", "epoch"),
            ("%d", "itr"),
            ("%.5f", "loss_pred"),
            ("%.4e", "loss_encoder"),
            ("%.4e", "encoder_reference"),
            ("%.4e", "encoder_static"),
            ("%.4e", "encoder_free"),
            # one more column only for a run that draws reversed clips, so
            # the file of every earlier run keeps its columns when resumed
            *([("%.4e", "encoder_reversed")] if log_reversed else []),
        )

    reg_logger = None
    if regularizer is not None and rank == 0:
        reg_logger = CSVLogger(
            os.path.join(folder, f"reg_r{rank}.csv"),
            ("%d", "epoch"),
            ("%d", "itr"),
            ("%.5f", "loss_main"),
            ("%.5f", "loss_reg"),
        )

    # -- init model
    encoder, predictor = init_video_model(
        uniform_power=uniform_power,
        use_mask_tokens=use_mask_tokens,
        num_mask_tokens=int(len(model_cfgs_mask) * len(model_fpcs)),
        zero_init_mask_tokens=zero_init_mask_tokens,
        device=device,
        patch_size=patch_size,
        max_num_frames=max_num_frames,
        tubelet_size=model_tubelet_size,
        model_name=model_name,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_num_heads=pred_num_heads,
        pred_embed_dim=pred_embed_dim,
        is_causal=is_causal,
        pred_is_causal=pred_is_causal,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        use_pred_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_rope=use_rope,
        use_activation_checkpointing=use_activation_checkpointing,
        return_all_tokens=predict_all,
        chop_last_n_tokens=shift_by_n,
        init_type=init_type,
        img_temporal_dim_size=img_temporal_dim_size,
        n_registers=n_registers,
        n_registers_predictor=n_registers_predictor,
        has_cls_first=has_cls_first,
        interpolate_rope=interpolate_rope,
        rope_theta=rope_theta,
        rope_temporal_scale=rope_temporal_scale,
        use_string=use_string,
        use_string_predictor=use_string_predictor,
        string_share_across_layers=string_share_across_layers,
        string_init_std=string_init_std,
        modality_embedding=modality_embedding,
        ffn_type=ffn_type,
        pred_ffn_type=pred_ffn_type,
        norm_type=norm_type,
        norm_out_type=norm_out_type,
        time_positions=time_positions,
        interval_embedding=interval_embedding,
        time_unit_s=time_unit_s,
        canonical_head=canonical_encoder_weight > 0,
    )
    if pretrained_encoder is not None:
        load_pretrained_encoder(encoder, pretrained_encoder, pretrained_encoder_key)
        logger.info(
            f"encoder initialised from {pretrained_encoder} [{pretrained_encoder_key}]; "
            "the predictor starts untrained"
        )
    target_encoder = copy.deepcopy(encoder)
    # -- V-JEPA 3 (G1): a frozen copy of the encoder as it is NOW, after any
    #    released weights were loaded and before any step.  It is never
    #    updated, never saved, and a resumed run rebuilds it the same way.
    #    The anchor loss compares the encoder with it; with canonical targets
    #    (G1b) it is also the teacher.
    frozen_encoder = None
    if anchor_weight > 0 or canonical_targets:
        frozen_encoder = copy.deepcopy(encoder).eval()
        for p in frozen_encoder.parameters():
            p.requires_grad_(False)

    if compile_model:
        logger.info("Compiling encoder, target_encoder, and predictor.")
        torch._dynamo.config.optimize_ddp = False
        encoder.compile()
        target_encoder.compile()
        predictor.compile()

    # -- V-JEPA 3: V-JEPA 2.1's own MaskCollator unless a `mask:` entry sets
    #    `truncation: random` or `hide_time_steps` (app/vjepa_3/masks.py).
    mask_collator = build_mask_collator(
        cfgs_mask=cfgs_mask,
        dataset_fpcs=dataset_fpcs,
        crop_size=crop_size,
        patch_size=patch_size,
        tubelet_size=tubelet_size,
    )

    transform = make_transforms(
        random_horizontal_flip=True,
        random_resize_aspect_ratio=ar_range,
        random_resize_scale=rr_scale,
        reprob=reprob,
        auto_augment=use_aa,
        motion_shift=motion_shift,
        crop_size=crop_size,
    )

    # -- init data-loaders/samplers
    if interval_settings is not None:
        # -- V-JEPA 3 (G1): same videos, transform and collator; the frames
        #    are chosen by app/vjepa_3/intervals.py and arrive with their times.
        (unsupervised_loader, unsupervised_sampler) = init_timed_data(
            root_path=dataset_paths,
            batch_size=batch_size,
            dataset_fpcs=dataset_fpcs,
            interval_settings=interval_settings,
            tubelet_size=tubelet_size,
            transform=transform,
            rank=data_rank,
            world_size=data_world_size,
            datasets_weights=datasets_weights,
            collator=mask_collator,
            num_workers=num_workers,
            pin_mem=pin_mem,
            persistent_workers=persistent_workers,
        )
        logger.info(f"interval sampling: {interval_settings}")
    else:
        (unsupervised_loader, unsupervised_sampler) = init_data(
            data=dataset_type,
            root_path=dataset_paths,
            batch_size=batch_size,
            training=True,
            # clip_len=clip_len,
            dataset_fpcs=dataset_fpcs,
            fps=fps,
            transform=transform,
            rank=data_rank,
            world_size=data_world_size,
            datasets_weights=datasets_weights,
            collator=mask_collator,
            num_workers=num_workers,
            pin_mem=pin_mem,
            persistent_workers=persistent_workers,
            log_dir=None,
        )
    try:
        _dlen = len(unsupervised_loader)
    except Exception:
        try:
            _dlen = unsupervised_loader.num_batches
        except Exception:
            _dlen = -1
    if ipe is None:
        ipe = _dlen
    logger.info(f"Using batch size of {batch_size}, fpcs of {dataset_fpcs}")
    logger.info(f"iterations per epoch/dataset length: {ipe}/{_dlen}")

    # zizi

    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        is_anneal=is_anneal,
        encoder=encoder,
        predictor=predictor,
        use_radamw=use_radamw,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        mixed_precision=mixed_precision,
        betas=betas,
        eps=eps,
    )
    encoder = DistributedDataParallel(encoder, static_graph=True)
    predictor = DistributedDataParallel(
        predictor, static_graph=False, find_unused_parameters=True
    )
    target_encoder = DistributedDataParallel(target_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    # -- momentum schedule
    momentum_scheduler = (
        ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)
        for i in range(int(ipe * num_epochs) + 1)
    )
    if lambda_warmup_frac is None:
        lambda_sched = Lambda_LinearWarmupHold(lambda_value=lambda_value)
    else:
        lambda_start, lambda_end = lambda_warmup_iters(
            lambda_warmup_frac, total_iters=ipe * num_epochs
        )
        lambda_sched = Lambda_LinearWarmupHold(
            lambda_value=lambda_value, start_iter=lambda_start, end_iter=lambda_end
        )
    logger.info(
        f"context-loss weight {lambda_value}: 0 until iteration {lambda_sched.start}, "
        f"full from {lambda_sched.end} (run length {ipe * num_epochs})"
    )

    start_epoch = 0
    # -- load training checkpoint
    print("Loadind checkpoint from: ", load_path)
    if load_model or os.path.exists(latest_path):
        (
            encoder,
            predictor,
            target_encoder,
            optimizer,
            scaler,
            start_epoch,
        ) = load_checkpoint(
            r_path=load_path,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler,
            is_anneal=is_anneal and not resume_anneal,
        )
        if not is_anneal or resume_anneal:
            for _ in range(start_epoch * ipe):
                scheduler.step()
                wd_scheduler.step()
                next(momentum_scheduler)
                mask_collator.step()

    # -- V-JEPA 3: which optimizer groups hold encoder parameters, found by
    #    identity AFTER any resume (load_state_dict replaces the group dicts,
    #    so a tag stored on a group would not survive it).
    #    Parameters that are NEW in a warm-started encoder (G1's interval
    #    embedding, which init_opt puts in a group of its own) are left out:
    #    `encoder_lr_scale` protects released weights, and these have none.
    _encoder_param_ids = {
        id(p) for n, p in encoder.named_parameters() if NEW_ENCODER_PARAM_TAG not in n
    }
    encoder_group_indices = [
        i
        for i, group in enumerate(optimizer.param_groups)
        if group["params"] and id(group["params"][0]) in _encoder_param_ids
    ]
    if freeze_encoder_iters > 0 or encoder_lr_scale != 1.0:
        logger.info(
            f"encoder: no optimizer step before iteration {freeze_encoder_iters}; "
            f"lr x{encoder_lr_scale} (optimizer groups {encoder_group_indices})"
        )

    def save_checkpoint(epoch, path):
        """Write a checkpoint; True if it is on disk (always True off rank 0)."""
        if rank != 0:
            return True
        save_dict = {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "opt": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "epoch": epoch,
            "loss": loss_meter.avg,
            "batch_size": batch_size,
            "world_size": world_size,
            "lr": lr,
        }
        # -- V-JEPA 3: write beside the target, then rename.  V-JEPA 2.1 wrote
        #    in place, so a crash or a full disk mid-write left a truncated
        #    latest.pth.tar and nothing to resume from.  os.replace is atomic:
        #    the old file stays whole until the new one is complete.
        tmp_path = path + ".tmp"
        try:
            torch.save(save_dict, tmp_path)
            os.replace(tmp_path, path)
            return True
        except Exception as e:
            logger.error(f"Encountered exception when saving checkpoint {path}: {e}")
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return False

    logger.info("Initializing loader...")
    unsupervised_sampler.set_epoch(start_epoch)
    loader = iter(unsupervised_loader)

    if skip_batches > 0:
        logger.info(f"Skip {skip_batches} batches")

        for itr in range(skip_batches):
            if itr % 10 == 0:
                logger.info(f"Skip {itr}/{skip_batches} batches")
            try:
                _ = next(loader)
            except Exception:
                loader = iter(unsupervised_loader)
                _ = next(loader)

    if sync_gc:
        gc.disable()
        gc.collect()

    trailing_losses = []
    step_count = 0

    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        logger.info("Epoch %d" % (epoch + 1))

        loss_meter = AverageMeter()
        mask_meters = {fpc: AverageMeter() for fpc in dataset_fpcs}
        iter_time_meter = AverageMeter()
        gpu_time_meter = AverageMeter()
        data_elapsed_time_meter = AverageMeter()

        for itr in range(ipe):
            itr_start_time = time.time()

            iter_retries = 0
            iter_successful = False
            while not iter_successful:
                try:
                    sample = next(loader)
                    iter_successful = True
                except StopIteration:
                    logger.info("Exhausted data loaders. Refreshing...")
                    if "airstore" in dataset_type.lower():
                        unsupervised_sampler.increase_epoch()
                    else:
                        unsupervised_sampler.set_epoch(epoch)
                    loader = iter(unsupervised_loader)
                except Exception as e:
                    NUM_RETRIES = 5
                    if iter_retries < NUM_RETRIES:
                        logger.warning(
                            f"Encountered exception when loading data (num retries {iter_retries}):\n{e}"
                        )
                        iter_retries += 1
                        time.sleep(5)
                    else:
                        raise RuntimeError(
                            f"Exceeded max retries ({NUM_RETRIES}) when loading data."
                        ) from e

            for _fpc_sample in sample:
                bs, fpc = _fpc_sample[0][-1][0].size()
                mask_meters[fpc].update(bs / batch_size)

            def load_clips():
                all_clips, all_masks_enc, all_masks_pred, all_weights = [], [], [], []
                all_times, all_native, all_extra = [], [], []
                for fpc_sample in sample:
                    udata, masks_enc, masks_pred = fpc_sample[:3]
                    all_clips += [udata[0][0].to(device, non_blocking=True)]
                    # -- V-JEPA 3 (G1b): one canonical frame per token, cut
                    #    from the same crop as the clip (app/vjepa_3/data.py).
                    if canonical_targets:
                        all_extra += [udata[0][1].to(device, non_blocking=True)]
                    # -- V-JEPA 3 (G1): with interval sampling the third item
                    #    of a sample is the time of every frame, [B, T] seconds
                    #    (app/vjepa_3/data.py); 2.1 has frame numbers there.
                    if interval_settings is not None:
                        all_times += [udata[2][0].float().to(device, non_blocking=True)]
                        all_native += [udata[2][1][:, 0].bool().to(device, non_blocking=True)]
                    all_masks_enc += [
                        [m.to(device, non_blocking=True) for m in masks_enc]
                    ]
                    all_masks_pred += [
                        [m.to(device, non_blocking=True) for m in masks_pred]
                    ]
                    # -- V-JEPA 3: a fourth item is present only when a mask
                    #    entry sets `target_weight`; an empty tensor marks a
                    #    mask without weights.
                    weights = fpc_sample[3] if len(fpc_sample) > 3 else [None] * len(masks_pred)
                    all_weights += [
                        [
                            None if w is None or w.numel() == 0 else w.to(device, non_blocking=True)
                            for w in weights
                        ]
                    ]
                return (
                    all_clips,
                    all_masks_enc,
                    all_masks_pred,
                    all_weights,
                    all_times,
                    all_native,
                    all_extra,
                )

            (
                clips,
                masks_enc,
                masks_pred,
                target_weights,
                clip_times,
                clip_native,
                clip_extra,
            ) = load_clips()
            # None unless the models take frame times: an arm that only varies
            # the sampling loads the times and does not show them to the model.
            frame_times = clip_times if models_take_times else None
            if timing_logger is not None:
                timing_logger.log(
                    epoch + 1, itr, *timing_summary(clip_times[0], tubelet_size, signed=log_reversed)
                )
            data_elapsed_time_ms = (time.time() - itr_start_time) * 1000.0

            if sync_gc and (itr + 1) % GARBAGE_COLLECT_ITR_FREQ == 0:
                logger.info("Running garbage collection...")
                gc.collect()

            # -- V-JEPA 3 isotropy diagnostic: decided out here so that
            #    train_step's closures only read it.
            diag_due = (
                diag_logger is not None
                and (epoch * ipe + itr) % sigreg_diag_freq == 0
            )
            diag_stats = {}
            reg_stats = {}
            anchor_stats = {}
            canonical_stats = {}
            global_itr = epoch * ipe + itr

            def train_step():
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()
                if encoder_lr_scale != 1.0:
                    for i in encoder_group_indices:
                        optimizer.param_groups[i]["lr"] = _new_lr * encoder_lr_scale

                def forward_target(c, embed_dim=embed_dim_encoder):
                    with torch.no_grad():
                        if canonical_targets:
                            # -- V-JEPA 3 (G1b): the frozen initial encoder on
                            #    every token's canonical pair.  The EMA encoder
                            #    is still updated below, for evaluation; it
                            #    supplies no targets.
                            h = canonical_features(
                                frozen_encoder,
                                c,
                                clip_extra,
                                tubelet_size,
                                interval_s=canonical_interval_s if models_take_times else None,
                                instant=(
                                    [instant_tokens(t, tubelet_size) for t in clip_times]
                                    if canonical_instant
                                    else None
                                ),
                                anchor=canonical_anchor,
                            )
                        else:
                            h = target_encoder(
                                c, gram_mode=False, training_mode=True, frame_times=frame_times
                            )
                        h_raw = h
                        if diag_due:
                            # Last deep-supervision level of the first clip
                            # group, BEFORE the loss-side F.layer_norm below:
                            # that standardisation would hide exactly the
                            # scale/shape information being measured.
                            diag_stats.update(
                                isotropy_report(
                                    h[0][:, :, -embed_dim:], seed=epoch * ipe + itr
                                )
                            )
                        new_h = []
                        for hi in h:
                            if levels_predictor > 1:
                                hi_0 = F.layer_norm(hi[:, :, :embed_dim], (embed_dim,))
                                hi_1 = F.layer_norm(
                                    hi[:, :, embed_dim : embed_dim * 2],
                                    (embed_dim,),
                                )
                                hi_2 = F.layer_norm(
                                    hi[:, :, embed_dim * 2 : embed_dim * 3],
                                    (embed_dim,),
                                )
                                hi_3 = F.layer_norm(hi[:, :, -embed_dim:], (embed_dim,))
                                hi_norm = torch.cat([hi_0, hi_1, hi_2, hi_3], dim=2)
                                new_h.append(hi_norm)
                            else:
                                new_h.append(F.layer_norm(hi, (hi.size(-1),)))
                        return new_h, h_raw

                def forward_context(clips, embed_dim=embed_dim_encoder):
                    modality = "video"
                    if img_temporal_dim_size is not None:
                        if clips[0].shape[2] == img_temporal_dim_size:
                            modality = "image"
                    z = encoder(
                        clips,
                        masks_enc,
                        gram_mode=False,
                        training_mode=True,
                        frame_times=frame_times,
                    )
                    predicted = predictor(
                        z, masks_enc, masks_pred, mod=modality, frame_times=frame_times
                    )
                    z_pred, z_context = predicted[0], predicted[1]
                    # -- V-JEPA 3 (G1b): with the canonical encoder term the
                    #    predictor's wrapper also returns its linear map of
                    #    the encoder's output (app/vjepa_3/wrappers.py).
                    z_mapped = predicted[2] if len(predicted) > 2 else None
                    if normalize_predictor:
                        z_pred = normalize_nested(z_pred, embed_dim)

                        if predict_all:
                            z_context = normalize_nested(z_context, embed_dim)
                    return z_pred, z_context, z, z_mapped

                def loss_fn(z, h, masks_to_apply, cls_loss, d_weights, t_weights=None):
                    if cls_loss:
                        h_cls = [hi[:, 0].unsqueeze(1) for hi in h]
                        h = [
                            apply_masks(hi[:, 1:], mi, concat=False)
                            for hi, mi in zip(h, masks_to_apply)
                        ]
                        loss, n = 0, 0
                        for zi, hi, hi_cls in zip(z, h, h_cls):
                            for zij, hij in zip(zi, hi):
                                h_term = torch.cat([hi_cls, hij], dim=1)
                                loss += (
                                    torch.mean(torch.abs(zij - h_term) ** loss_exp)
                                    / loss_exp
                                )
                                n += 1

                        loss /= n
                        return loss
                    else:
                        h = [
                            apply_masks(hi, mi, concat=False)
                            for hi, mi in zip(h, masks_to_apply)
                        ]

                        if d_weights is not None:
                            loss, n = 0, 0
                            for zi, hi, d_i in zip(z, h, d_weights):
                                for zij, hij, d_ij in zip(zi, hi, d_i):
                                    loss_n = torch.abs(zij - hij) ** loss_exp * (
                                        1 / d_ij.unsqueeze(2)
                                    )
                                    loss += torch.mean(loss_n) / loss_exp
                                    n += 1
                            loss /= n
                            return loss
                        else:
                            loss, n = 0, 0
                            if t_weights is None:
                                t_weights = [[None] * len(zi) for zi in z]
                            for zi, hi, wi in zip(z, h, t_weights):
                                for zij, hij, wij in zip(zi, hi, wi):
                                    if wij is None:
                                        loss += (
                                            torch.mean(torch.abs(zij - hij) ** loss_exp)
                                            / loss_exp
                                        )
                                    else:
                                        loss += weighted_error(zij, hij, wij, loss_exp)
                                    n += 1
                            loss /= n
                            return loss

                # Step 1. Forward
                with torch.amp.autocast("cuda", dtype=dtype, enabled=mixed_precision):
                    h, h_raw = forward_target(clips)
                    z_pred, z_context, z_enc, z_mapped = forward_context(clips)
                    loss = 0
                    loss_pred = loss_fn(
                        z_pred,
                        h,
                        masks_pred,
                        cls_loss=has_cls_first,
                        d_weights=None,
                        t_weights=target_weights,
                    )
                    loss += loss_pred

                    # Context loss
                    if predict_all:
                        distance_weights = compute_mask_distance(
                            masks_pred, masks_enc, grid_size, offset_context_loss
                        )
                        if weight_distance_loss:
                            d_weights = distance_weights
                        else:
                            d_weights = None
                        loss_context = loss_fn(
                            z_context, h, masks_enc, cls_loss=False, d_weights=d_weights
                        )
                        if lambda_progressive:
                            lambda_value_step = lambda_sched.value(epoch * ipe + itr)
                        else:
                            lambda_value_step = lambda_value
                        loss += loss_context * lambda_value_step

                    # -- V-JEPA 3 (G1): optional anchor to the initial encoder
                    #    on natively sampled clips (all clips when there is
                    #    no interval sampling).  The frozen copy sees the same
                    #    visible tokens as the encoder.  If it takes frame
                    #    times it is given the evenly spaced reference grid,
                    #    on which it computes exactly what the released model
                    #    computes with integer positions.
                    if anchor_weight > 0:
                        native = (
                            clip_native
                            if interval_settings is not None
                            else [torch.ones(len(c), dtype=torch.bool, device=device) for c in clips]
                        )
                        grid = None
                        if models_take_times:
                            grid = [
                                (time_unit_s / tubelet_size)
                                * torch.arange(c.shape[2], device=device, dtype=torch.float32)[None].expand(len(c), -1)
                                for c in clips
                            ]
                        with torch.no_grad():
                            anchored = frozen_encoder(
                                clips, masks_enc, gram_mode=False, training_mode=True, frame_times=grid
                            )
                        loss_anchor, share = anchor_distance(z_enc, anchored, native)
                        anchor_stats["loss"] = float(loss_anchor.detach())
                        anchor_stats["share"] = share
                        loss = loss + anchor_weight * loss_anchor

                    # -- V-JEPA 3 (G1b): the canonical encoder term.  A linear
                    #    map of the encoder's output at every visible token,
                    #    held to the frozen encoder's feature of that token's
                    #    canonical pair (final output level, before the
                    #    loss-side layer norm).  On every clip, not only the
                    #    natively sampled ones.
                    if canonical_targets:
                        canonical_stats["pred"] = float(loss_pred.detach())
                    if canonical_encoder_weight > 0:
                        loss_canonical, per_kind = canonical_encoder_loss(
                            z_mapped,
                            h_raw,
                            masks_enc,
                            embed_dim_encoder,
                            kinds=[
                                clip_kinds(t, n, tubelet_size)
                                for t, n in zip(clip_times, clip_native)
                            ],
                        )
                        canonical_stats["encoder"] = float(loss_canonical.detach())
                        canonical_stats["per_kind"] = per_kind
                        loss = loss + canonical_encoder_weight * loss_canonical

                    # -- V-JEPA 3: optional regulariser on the encoder tokens.
                    #    Skipped entirely when off, so the default path is
                    #    V-JEPA 2.1's.  The regulariser computes in float32
                    #    whatever the autocast dtype.
                    if regularizer is not None:
                        loss_reg = regularizer(
                            gather_reg_tokens(
                                z_enc, embed_dim_encoder, reg_max_tokens, seed=global_itr
                            ),
                            seed=global_itr,
                        )
                        reg_stats["main"] = float(loss.detach())
                        reg_stats["reg"] = float(loss_reg.detach())
                        loss = loss + reg_weight * loss_reg

                # Step 2. Backward & step
                run_step = True
                if loss_reg_std_mult is not None:
                    meanval = np.mean(trailing_losses)
                    stdval = np.std(trailing_losses)
                    max_bound = meanval + loss_reg_std_mult * stdval
                    if (
                        loss > max_bound
                        and epoch > loss_reg_min_epoch
                        and len(trailing_losses)
                        > int(0.5 * loss_reg_num_tracking_steps)
                    ):
                        run_step = False
                        loss.backward()
                        logger.info(
                            f"Loss {loss} is above bound {meanval} + {loss_reg_std_mult} * {stdval}. Skipping step."
                        )

                if run_step:
                    if mixed_precision:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                    else:
                        loss.backward()
                    if global_itr < freeze_encoder_iters:
                        # AdamW skips a parameter whose grad is None: no
                        # update and no weight decay, so the encoder (and so
                        # its EMA copy) stays exactly where it started.
                        for p in encoder.parameters():
                            p.grad = None
                    if clip_grad is not None:
                        torch.nn.utils.clip_grad_norm_(
                            [
                                p
                                for model in (encoder, predictor)
                                for p in model.parameters()
                                if p.grad is not None
                            ],
                            float(clip_grad),
                        )
                    if mixed_precision:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                optimizer.zero_grad()

                # Step 3. momentum update of target encoder
                m = min(next(momentum_scheduler), ema[1])
                # -- V-JEPA 3: while the encoder is frozen the target already
                #    equals it, and m*x + (1-m)*x is not exactly x in floating
                #    point, so the update is skipped rather than left to drift.
                #    The schedule above still advances.  freeze_encoder_iters
                #    is 0 by default, so this is always taken in a 2.1 run.
                if global_itr >= freeze_encoder_iters:
                    with torch.no_grad():
                        params_k = []
                        params_q = []
                        for param_q, param_k in zip(
                            encoder.parameters(), target_encoder.parameters()
                        ):
                            params_k.append(param_k)
                            params_q.append(param_q)
                        torch._foreach_mul_(params_k, m)
                        torch._foreach_add_(params_k, params_q, alpha=1 - m)

                return (
                    float(loss.detach()),
                    _new_lr,
                    _new_wd,
                    run_step,
                )

            (
                loss,
                _new_lr,
                _new_wd,
                run_step,
            ), gpu_etime_ms = gpu_timer(train_step)
            iter_elapsed_time_ms = (time.time() - itr_start_time) * 1000.0
            loss_meter.update(loss)
            iter_time_meter.update(iter_elapsed_time_ms)
            gpu_time_meter.update(gpu_etime_ms)
            data_elapsed_time_meter.update(data_elapsed_time_ms)

            if loss_reg_std_mult is not None:
                if run_step:
                    trailing_losses.append(loss)
                    if len(trailing_losses) > loss_reg_num_tracking_steps:
                        trailing_losses = trailing_losses[1:]
                else:
                    step_count += 1
                    if step_count > MAX_REPEAT_COUNTS:
                        raise RuntimeError(
                            "Loss is above bound for too many tries. Exiting."
                        )

            # -- Logging
            def log_stats():
                csv_logger.log(
                    epoch + 1,
                    itr,
                    loss,
                    iter_elapsed_time_ms,
                    gpu_etime_ms,
                    data_elapsed_time_ms,
                )
                if reg_stats and reg_logger is not None:
                    reg_logger.log(epoch + 1, itr, reg_stats["main"], reg_stats["reg"])
                if anchor_stats and anchor_logger is not None:
                    anchor_logger.log(epoch + 1, itr, anchor_stats["loss"], anchor_stats["share"])
                if canonical_stats and canonical_logger is not None:
                    nan = float("nan")
                    n_kinds = 4 if log_reversed else 3
                    per_kind = (canonical_stats.get("per_kind") or [None] * n_kinds)[:n_kinds]
                    canonical_logger.log(
                        epoch + 1,
                        itr,
                        canonical_stats["pred"],
                        canonical_stats.get("encoder", nan),
                        *[nan if value is None else value for value in per_kind],
                    )
                if weight_logger is not None:
                    sent = torch.cat(
                        [w.flatten() for group in target_weights for w in group if w is not None]
                    )
                    weight_logger.log(
                        epoch + 1, itr, float(sent.mean()), float((sent > 0.5).float().mean())
                    )
                if diag_stats:
                    diag_logger.log(
                        epoch + 1,
                        itr,
                        diag_stats["sigreg_raw"],
                        diag_stats["sigreg_std"],
                        diag_stats["n"],
                    )
                    logger.info(
                        "[%d, %5d] isotropy: sigreg_raw %.3f (floor %.2f) "
                        "sigreg_std %.3f (floor %.2f) [n: %d]"
                        % (
                            epoch + 1,
                            itr,
                            diag_stats["sigreg_raw"],
                            gaussian_floor(),
                            diag_stats["sigreg_std"],
                            gaussian_floor(standardized=True),
                            diag_stats["n"],
                        )
                    )
                if (
                    (itr % log_freq == 0)
                    or (itr == ipe - 1)
                    or np.isnan(loss)
                    or np.isinf(loss)
                ):
                    logger.info(
                        "[%d, %5d] loss: %.3f "
                        "masks: %s "
                        "[wd: %.2e] [lr: %.2e] "
                        "[mem: %.2e] "
                        "[iter: %.1f ms] "
                        "[gpu: %.1f ms] "
                        "[data: %.1f ms]"
                        % (
                            epoch + 1,
                            itr,
                            loss_meter.avg,
                            "["
                            + ", ".join(
                                [
                                    f"{k}: " + "%.1f" % mask_meters[k].avg
                                    for k in mask_meters
                                ]
                            )
                            + "]",
                            _new_wd,
                            _new_lr,
                            torch.cuda.max_memory_allocated() / 1024.0**2,
                            iter_time_meter.avg,
                            gpu_time_meter.avg,
                            data_elapsed_time_meter.avg,
                        )
                    )

            log_stats()
            assert not np.isnan(loss), "loss is nan"

        # -- Save Checkpoint
        logger.info("avg. loss %.3f" % loss_meter.avg)
        if (epoch + 1) % CHECKPOINT_FREQ == 0 or epoch == (num_epochs - 1):
            saved = save_checkpoint(epoch + 1, latest_path)
            if save_every_freq > 0 and (epoch + 1) % save_every_freq == 0:
                save_every_file = f"e{epoch}.pth.tar"
                save_every_path = os.path.join(folder, save_every_file)
                saved = save_checkpoint(epoch + 1, save_every_path) and saved
            # -- V-JEPA 3: a run that ends without its final checkpoint has
            #    produced nothing.  Fail, so the launcher exits non-zero and a
            #    shell loop over arms stops instead of moving on.
            if epoch == (num_epochs - 1) and not saved:
                raise RuntimeError(
                    f"final checkpoint could not be written to {folder}; see the log above"
                )
