#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2019 Shigeki Karita
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Decoder self-attention layer definition."""

import torch
from torch import nn

from espnet.nets.pytorch_backend.transformer.layer_norm import LayerNorm


class BlockDecoderLayer(nn.Module):
    """Single decoder layer module.

    Args:
        size (int): Input dimension.
        self_attn (torch.nn.Module): Self-attention module instance.
            `MultiHeadedAttention` instance can be used as the argument.
        src_attn (torch.nn.Module): Self-attention module instance.
            `MultiHeadedAttention` instance can be used as the argument.
        feed_forward (torch.nn.Module): Feed-forward module instance.
            `PositionwiseFeedForward`, `MultiLayeredConv1d`, or `Conv1dLinear` instance
            can be used as the argument.
        dropout_rate (float): Dropout rate.
        normalize_before (bool): Whether to use layer_norm before the first block.
        concat_after (bool): Whether to concat attention layer's input and output.
            if True, additional linear will be applied.
            i.e. x -> x + linear(concat(x, att(x)))
            if False, no additional linear will be applied. i.e. x -> x + att(x)
        sequential_attn (bool): computes attn first on pre_x then on x,
                thereby attending to two sources in sequence.


    """
    def __init__(
        self,
        size,
        self_attn,
        src_attn,
        src_attn2,
        feed_forward,
        feed_forward_macaron,
        dropout_rate,
        normalize_before=True,
        use_final_norm=False,
        concat_after=False,
    ):
        """Construct an DecoderLayer object."""
        super(BlockDecoderLayer, self).__init__()
        self.size = size
        
        self.ff_scale = 1.0
        self.feed_forward = feed_forward
        self.norm_ff = LayerNorm(size)
        
        self.feed_forward_macaron = feed_forward_macaron
        if self.feed_forward_macaron is not None:
            self.ff_scale = 0.5
            self.norm_ff_macaron = LayerNorm(size)
        
        self.self_attn = self_attn
        if self.self_attn is not None:
            self.norm_self_mha = LayerNorm(size)
        
        self.src_attn = src_attn
        if self.src_attn is not None:
            self.norm_src_mha = LayerNorm(size)
            
        self.src_attn2 = src_attn2
        if self.src_attn2 is not None:
            self.norm_src_mha2 = LayerNorm(size)
        
        self.use_final_norm = use_final_norm
        if self.use_final_norm:
            self.norm_final = LayerNorm(size)
        
        self.dropout = nn.Dropout(dropout_rate)
        self.normalize_before = normalize_before
        self.concat_after = concat_after
        if self.concat_after:
            if self.self_attn is not None:
                self.concat_linear1 = nn.Linear(size + size, size)
            if self.src_attn is not None:
                self.concat_linear2 = nn.Linear(size + size, size)
            if self.src_attn2 is not None:
                self.concat_linear3 = nn.Linear(size + size, size)
            if sequential_attn is not None:
                self.concat_linear4 = nn.Linear(size + size, size)

    def forward(
        self,
        tgt,
        tgt_mask,
        memory=None,
        memory_mask=None,
        ys=None, 
        ys_mask=None,
        cache=None,
        block_size=1,
        pre_memory=None,
        pre_memory_mask=None,
    ):
        """Compute decoded features.

        Args:
            tgt (torch.Tensor): Input tensor (#batch, maxlen_out, size).
            tgt_mask (torch.Tensor): Mask for input tensor (#batch, maxlen_out).
            memory (torch.Tensor): Encoded memory, float32 (#batch, maxlen_in, size).
            memory_mask (torch.Tensor): Encoded memory mask (#batch, 1, maxlen_in).
            cache (List[torch.Tensor]): List of cached tensors.
                Each tensor shape should be (#batch, maxlen_out - 1, size).
            pre_memory (torch.Tensor): Encoded memory (#batch, maxlen_in, size).
            pre_memory_mask (torch.Tensor): Encoded memory mask (#batch, maxlen_in).

        Returns:
            torch.Tensor: Output tensor(#batch, maxlen_out, size).
            torch.Tensor: Mask for output tensor (#batch, maxlen_out).
            torch.Tensor: Encoded memory (#batch, maxlen_in, size).
            torch.Tensor: Encoded memory mask (#batch, maxlen_in).

        """
        if self.feed_forward_macaron is not None:
            residual = tgt
            if self.normalize_before:
                tgt = self.norm_ff_macaron(tgt)
            tgt = residual + self.ff_scale * self.dropout(self.feed_forward_macaron(tgt))
            if not self.normalize_before:
                tgt = self.norm_ff_macaron(tgt)
        
        if self.self_attn is not None:
            residual = tgt
            if self.normalize_before:
                tgt = self.norm_self_mha(tgt)

            if cache is None:
                tgt_q = tgt
                tgt_q_mask = tgt_mask
            else:
                # compute only the last frame query keeping dim: max_time_out -> 1
                assert cache.shape == (
                    tgt.shape[0],
                    tgt.shape[1] - block_size,
                    self.size,
                ), f"{cache.shape} == {(tgt.shape[0], tgt.shape[1] - block_size, self.size)}"
                tgt_q = tgt[:, -block_size:, :]
                residual = residual[:, -block_size:, :]
                tgt_q_mask = None
                if tgt_mask is not None:
                    tgt_q_mask = tgt_mask[:, -block_size:, :]

            if self.concat_after:
                tgt_concat = torch.cat(
                    (tgt_q, self.self_attn(tgt_q, tgt, tgt, tgt_q_mask)), dim=-1
                )
                x = residual + self.concat_linear1(tgt_concat)
            else:
                x = residual + self.dropout(self.self_attn(tgt_q, tgt, tgt, tgt_q_mask))
            if not self.normalize_before:
                x = self.norm_self_mha(x)
        else:
            x = tgt

        if self.src_attn is not None:
            residual = x
            if self.normalize_before:
                x = self.norm_src_mha(x)
            if self.concat_after:
                x_concat = torch.cat(
                    (x, self.src_attn(x, ys, ys, ys_mask)), dim=-1
                )
                x = residual + self.concat_linear2(x_concat)
            else:
                x = residual + self.dropout(self.src_attn(x, ys, ys, ys_mask))
            if not self.normalize_before:
                x = self.norm_src_mha(x)
        
        if self.src_attn2 is not None:
            residual = x
            if self.normalize_before:
                x = self.norm_src_mha2(x)
            if self.concat_after:
                x_concat = torch.cat(
                    (x, self.src_attn2(x, memory, memory, memory_mask)), dim=-1
                )
                x = residual + self.concat_linear3(x_concat)
            else:
                x = residual + self.dropout(self.src_attn2(x, memory, memory, memory_mask))
            if not self.normalize_before:
                x = self.norm_src_mha2(x)

        residual = x
        if self.normalize_before:
            x = self.norm_ff(x)
        x = residual + self.ff_scale * self.dropout(self.feed_forward(x))
        if not self.normalize_before:
            x = self.norm_ff(x)

        if self.use_final_norm:
            x = self.norm_final(x)
        
        if cache is not None:
            x = torch.cat([cache, x], dim=1)        

        if pre_memory is not None:
            return x, tgt_mask, memory, memory_mask, None, pre_memory, pre_memory_mask
        return x, tgt_mask, memory, memory_mask
