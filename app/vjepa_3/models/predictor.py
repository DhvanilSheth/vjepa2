# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from functools import partial

import torch
import torch.nn as nn

from src.masks.utils import apply_masks
from src.utils.tensors import repeat_interleave_batch, trunc_normal_

from app.vjepa_3.models.utils.ffn import resolve_ffn_type
from app.vjepa_3.models.utils.modules import DEFAULT_ROPE_THETA, Block
from app.vjepa_3.models.utils.norms import build_norm_layer
from app.vjepa_3.models.utils.string import CayleySTRING
from app.vjepa_3.models.utils.timing import (
    IntervalEmbedding,
    repeat_to_batch,
    time_positions,
    token_spacing,
    token_timing,
)


class VisionTransformerPredictor(nn.Module):
    """Vision Transformer Predictor"""

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        num_frames=1,
        tubelet_size=2,
        embed_dim=768,
        predictor_embed_dim=384,
        out_embed_dim=None,
        depth=6,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        uniform_power=False,
        use_mask_tokens=False,
        num_mask_tokens=2,
        zero_init_mask_tokens=True,
        use_silu=False,
        wide_silu=True,
        is_causal=False,
        use_activation_checkpointing=False,
        return_all_tokens=False,
        chop_last_n_tokens=0,
        use_rope=False,
        n_registers=0,
        has_cls_first=False,
        interpolate_rope=False,
        modality_embedding=True,
        img_temporal_dim_size=None,
        teacher_embed_dim=None,
        # -- V-JEPA 3 RoPE frequency control.  Named params, NOT **kwargs.
        rope_theta=DEFAULT_ROPE_THETA,
        rope_temporal_scale=1.0,
        # -- V-JEPA 3 Cayley-STRING.  Separate flag from the encoder's:
        #    the predictor's RoPE never receives T/H_patches/W_patches
        #    (see forward below) and runs on re-sorted token sequences,
        #    so it is a genuinely different positional regime and is
        #    worth ablating independently.
        use_string=False,
        string_share_across_layers=False,
        string_init_std=0.0,
        # -- V-JEPA 3 FFN / norm variants; see vision_transformer.py.  Here
        #    norm_out_type covers `predictor_norm`.
        ffn_type=None,
        norm_type=None,
        norm_out_type=None,
        # -- V-JEPA 3 (G1) time as an input; see vision_transformer.py.
        time_positions=False,
        interval_embedding=False,
        time_unit_s=0.5333,
        **kwargs
    ):
        super().__init__()
        ffn_type = resolve_ffn_type(ffn_type, use_silu)
        if norm_type is not None:
            norm_layer = build_norm_layer(norm_type)
        out_norm_layer = (
            build_norm_layer(norm_out_type) if norm_out_type is not None else norm_layer
        )
        self.return_all_tokens = return_all_tokens
        self.chop_last_n_tokens = chop_last_n_tokens
        self.has_cls_first = has_cls_first

        # -- V-JEPA 3: same defect class as embed_dim_encoder in train.py.
        #    V-JEPA 2.1 had no `else`, so any pred_depth outside this set left
        #    `all_hierarchical_layers` unbound and raised a bare
        #    UnboundLocalError on the next line -- which names the variable,
        #    not the actual problem (an unsupported pred_depth).  Fail with a
        #    message that says what to change.
        HIERARCHICAL_LAYERS_BY_DEPTH = {
            4: [0, 1, 2, 3],
            8: [1, 3, 5, 7],
            12: [2, 5, 8, 11],
            20: [4, 9, 14, 19],
            24: [4, 11, 17, 23],
            40: [9, 19, 29, 39],
        }
        if depth not in HIERARCHICAL_LAYERS_BY_DEPTH:
            raise ValueError(
                f"Unsupported predictor depth {depth}. The four deep-supervision "
                f"tap points are hardcoded per depth; known depths are "
                f"{sorted(HIERARCHICAL_LAYERS_BY_DEPTH)}. Add an entry to "
                f"HIERARCHICAL_LAYERS_BY_DEPTH to support a new pred_depth."
            )
        all_hierarchical_layers = HIERARCHICAL_LAYERS_BY_DEPTH[depth]

        n_output_distillation = kwargs.get("n_output_distillation", len(all_hierarchical_layers))
        self.hierarchical_layers = all_hierarchical_layers[-n_output_distillation:]

        act_layer_mlp = nn.SiLU if use_silu else nn.GELU
        if len(self.hierarchical_layers) == 1:
            self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)
        else:
            self.predictor_embed = nn.Sequential(
                nn.Linear(embed_dim * len(self.hierarchical_layers), embed_dim, bias=True),
                act_layer_mlp(),
                nn.Linear(embed_dim, predictor_embed_dim, bias=True),
            )

        self.mask_tokens = None
        self.num_mask_tokens = 0
        if use_mask_tokens:
            self.num_mask_tokens = num_mask_tokens
            self.mask_tokens = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
                    for i in range(num_mask_tokens)
                ]
            )

        if type(img_size) is int:
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.is_video = num_frames > 1

        self.grid_height = img_size[0] // self.patch_size
        self.grid_width = img_size[1] // self.patch_size
        self.grid_depth = num_frames // self.tubelet_size
        self.use_activation_checkpointing = use_activation_checkpointing

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        if self.is_video:
            self.num_patches = (
                (num_frames // tubelet_size)
                * (img_size[0] // patch_size)
                * (img_size[1] // patch_size)
            )
        else:
            self.num_patches = (img_size[0] // patch_size) * (
                img_size[1] // patch_size
            )

        self.modality_embedding = False
        if img_temporal_dim_size is not None:
            if modality_embedding:
                self.video_mod_embed = nn.Parameter(
                    torch.zeros(1, 1, predictor_embed_dim)
                )
                nn.init.normal_(self.video_mod_embed, std=1e-6)
                self.img_mod_embed = nn.Parameter(
                    torch.zeros(1, 1, predictor_embed_dim)
                )
                nn.init.normal_(self.img_mod_embed, std=1e-6)
                self.modality_embedding = True

        self.uniform_power = uniform_power

        self.use_rope = use_rope
        self.predictor_blocks = nn.ModuleList(
            [
                Block(
                    use_rope=use_rope,
                    grid_size=self.grid_height,
                    grid_depth=self.grid_depth,
                    dim=predictor_embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    act_layer=nn.SiLU if use_silu else nn.GELU,
                    is_causal=is_causal,
                    wide_silu=wide_silu,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    n_registers=n_registers,
                    has_cls_first=has_cls_first,
                    interpolate_rope=interpolate_rope,
                    patch_size=patch_size,
                    rope_theta=rope_theta,
                    rope_temporal_scale=rope_temporal_scale,
                    ffn_type=ffn_type,
                )
                for i in range(depth)
            ]
        )

        # -- V-JEPA 3 Cayley-STRING; None unless enabled, so the
        #    state_dict key set is unchanged by default.
        self.string = (
            CayleySTRING(
                head_dim=predictor_embed_dim // num_heads,
                num_layers=1 if string_share_across_layers else depth,
                init_std=string_init_std,
            )
            if use_string
            else None
        )

        if out_embed_dim is None:
            if teacher_embed_dim is not None:
                out_embed_dim = teacher_embed_dim // len(self.hierarchical_layers)
            else:
                out_embed_dim = embed_dim
        self.predictor_norm = out_norm_layer(predictor_embed_dim)
        self.predictor_proj = nn.Linear(
            predictor_embed_dim,
            len(self.hierarchical_layers) * out_embed_dim,
            bias=True,
        )
        if self.return_all_tokens:
            self.predictor_proj_context = nn.Linear(
                predictor_embed_dim,
                out_embed_dim * len(self.hierarchical_layers),
                bias=True,
            )

        self.init_std = init_std
        if not zero_init_mask_tokens:
            for mt in self.mask_tokens:
                trunc_normal_(mt, std=init_std)

        self.apply(self._init_weights)
        self._rescale_blocks()

        # -- V-JEPA 3 (G1).  After the weight initialisation, for the same
        #    reason as in the encoder.
        self.time_positions = bool(time_positions)
        self.time_unit_s = float(time_unit_s)
        if self.time_positions and not use_rope:
            raise ValueError("time_positions replaces the rotary temporal index; it needs use_rope")
        self.interval_embed = (
            IntervalEmbedding(predictor_embed_dim, self.time_unit_s / tubelet_size, self.time_unit_s)
            if interval_embedding
            else None
        )

    @property
    def takes_frame_times(self):
        return self.time_positions or self.interval_embed is not None

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.predictor_blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def forward(self, x, masks_x, masks_y, mod="video", mask_index=1, frame_times=None):
        """
        :param x: context tokens
        :param masks_x: indices of context tokens in input
        :params masks_y: indices of target tokens in input
        :param frame_times: [B, T] seconds; required for video when
            `time_positions` or `interval_embedding` is on
        """
        assert (masks_x is not None) and (
            masks_y is not None
        ), "Cannot run predictor without mask indices"
        if not isinstance(masks_x, list):
            masks_x = [masks_x]
        if not isinstance(masks_y, list):
            masks_y = [masks_y]

        B = len(x) // len(masks_x)

        x = self.predictor_embed(x)
        _, N_ctxt, D = x.shape

        if not self.use_rope:
            x_pos_embed = self.predictor_pos_embed.repeat(B, 1, 1)
            x += apply_masks(x_pos_embed, masks_x)

        mask_index = mask_index % self.num_mask_tokens
        pred_tokens = self.mask_tokens[mask_index]
        pred_tokens = pred_tokens.repeat(B, self.num_patches, 1)
        pred_tokens = apply_masks(pred_tokens, masks_y)

        if not self.use_rope:
            pos_embs = self.predictor_pos_embed.repeat(B, 1, 1)
            pos_embs = apply_masks(pos_embs, masks_y)
            pos_embs = repeat_interleave_batch(pos_embs, B, repeat=len(masks_x))
            pred_tokens += pos_embs

        x = x.repeat(len(masks_x), 1, 1)
        x = torch.cat([x, pred_tokens], dim=1)

        masks_x = torch.cat(masks_x, dim=0)
        masks_y = torch.cat(masks_y, dim=0)
        masks = torch.cat([masks_x, masks_y], dim=1)

        argsort = torch.argsort(masks, dim=1)
        masks = torch.stack([masks[i, row] for i, row in enumerate(argsort)], dim=0)
        x = torch.stack([x[i, row, :] for i, row in enumerate(argsort)], dim=0)

        if self.chop_last_n_tokens > 0:
            x = x[:, : -self.chop_last_n_tokens]
            masks = masks[:, : -self.chop_last_n_tokens]

        if self.modality_embedding:
            if mod == "image":
                x += self.img_mod_embed.repeat(B, 1, 1)
            else:
                x += self.video_mod_embed.repeat(B, 1, 1)

        # -- V-JEPA 3 (G1).  `masks` now holds, per token of the sorted
        #    sequence (context and targets together), its index in the full
        #    clip; its time-step follows from the grid.  A target token has
        #    no content, so its time and its interval are all it knows about
        #    WHAT moment it is asked to describe.
        time_pos = None
        if mod != "image" and self.takes_frame_times:
            if frame_times is None:
                raise ValueError(
                    "this predictor takes the time of every frame (time_positions / "
                    "interval_embedding); call it with frame_times=[B, T] seconds"
                )
            mid, interval = token_timing(frame_times.to(x.device), self.tubelet_size)
            if self.interval_embed is not None:
                steps = (masks // (self.grid_height * self.grid_width)).long()  # [B', N]
                per_step = self.interval_embed(interval, token_spacing(mid))
                per_step = repeat_to_batch(per_step, x.shape[0]).to(x.dtype)
                x = x + per_step.gather(1, steps[..., None].expand(-1, -1, per_step.shape[-1]))
            if self.time_positions:
                time_pos = repeat_to_batch(time_positions(mid, self.time_unit_s), x.shape[0])

        # -- V-JEPA 3 STRING: one batched solve per forward, outside the
        #    block loop and outside the checkpoint boundary.  See the matching
        #    comment in vision_transformer.py and the DDP note in string.py.
        string_bases = self.string() if self.string is not None else None

        for i, blk in enumerate(self.predictor_blocks):
            string_P = (
                self.string.basis_for_layer(string_bases, i)
                if string_bases is not None
                else None
            )
            if self.use_activation_checkpointing:
                x, attn = torch.utils.checkpoint.checkpoint(
                    blk, x, masks, use_reentrant=False, string_P=string_P, time_pos=time_pos
                )
            else:
                x, attn = blk(x, mask=masks, string_P=string_P, time_pos=time_pos)
        x = self.predictor_norm(x)

        if not self.return_all_tokens:
            reverse_argsort = torch.argsort(argsort, dim=1)
            x = torch.stack(
                [x[i, row, :] for i, row in enumerate(reverse_argsort)], dim=0
            )
            x = x[:, N_ctxt:, :]
            x = self.predictor_proj(x)
            return x, None
        else:
            reverse_argsort = torch.argsort(argsort, dim=1)
            x = torch.stack(
                [x[i, row, :] for i, row in enumerate(reverse_argsort)], dim=0
            )
            x_pred = x[:, N_ctxt:, :]
            x_context = x[:, :N_ctxt, :]
            x_pred = self.predictor_proj(x_pred)
            x_context = self.predictor_proj_context(x_context)
            return x_pred, x_context


def vit_predictor(**kwargs):
    model = VisionTransformerPredictor(
        mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs
    )
    return model
