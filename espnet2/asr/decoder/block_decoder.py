# Copyright 2019 Shigeki Karita
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Decoder definition."""
from typing import Any, List, Sequence, Tuple

import torch
from typeguard import typechecked

from espnet2.asr.decoder.abs_decoder import AbsDecoder
from espnet.nets.pytorch_backend.nets_utils import get_activation, make_pad_mask
from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention
from espnet.nets.pytorch_backend.transformer.decoder_layer import DecoderLayer
from espnet2.asr.layers.block_decoder_layer import BlockDecoderLayer
from espnet.nets.pytorch_backend.transformer.dynamic_conv import DynamicConvolution
from espnet.nets.pytorch_backend.transformer.dynamic_conv2d import DynamicConvolution2D
from espnet.nets.pytorch_backend.transformer.embedding import PositionalEncoding
from espnet.nets.pytorch_backend.transformer.layer_norm import LayerNorm
from espnet.nets.pytorch_backend.transformer.lightconv import LightweightConvolution
from espnet.nets.pytorch_backend.transformer.lightconv2d import LightweightConvolution2D
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask, subsequent_block_mask, block_mask
from espnet.nets.pytorch_backend.transformer.positionwise_feed_forward import (
    PositionwiseFeedForward,
)
from espnet.nets.pytorch_backend.transformer.repeat import repeat
from espnet.nets.scorer_interface import BatchScorerInterface


class BaseTransformerDecoder(AbsDecoder, BatchScorerInterface):
    """Base class of Transfomer decoder module.

    Args:
        vocab_size: output dim
        encoder_output_size: dimension of attention
        attention_heads: the number of heads of multi head attention
        linear_units: the number of units of position-wise feed forward
        num_blocks: the number of decoder blocks
        dropout_rate: dropout rate
        self_attention_dropout_rate: dropout rate for attention
        input_layer: input layer type
        use_output_layer: whether to use output layer
        pos_enc_class: PositionalEncoding or ScaledPositionalEncoding
        normalize_before: whether to use layer_norm before the first block
        concat_after: whether to concat attention layer's input and output
            if True, additional linear will be applied.
            i.e. x -> x + linear(concat(x, att(x)))
            if False, no additional linear will be applied.
            i.e. x -> x + att(x)
    """

    @typechecked
    def __init__(
        self,
        vocab_size: int,
        encoder_output_size: int,
        dropout_rate: float = 0.1,
        positional_dropout_rate: float = 0.1,
        input_layer: str = "embed",
        use_output_layer: bool = True,
        pos_enc_class=PositionalEncoding,
        normalize_before: bool = True,
    ):
        super().__init__()
        attention_dim = encoder_output_size

        if input_layer == "embed":
            self.embed = torch.nn.Sequential(
                torch.nn.Embedding(vocab_size, attention_dim),
                pos_enc_class(attention_dim, positional_dropout_rate),
            )
        elif input_layer == "linear":
            self.embed = torch.nn.Sequential(
                torch.nn.Linear(vocab_size, attention_dim),
                torch.nn.LayerNorm(attention_dim),
                torch.nn.Dropout(dropout_rate),
                torch.nn.ReLU(),
                pos_enc_class(attention_dim, positional_dropout_rate),
            )
        else:
            raise ValueError(f"only 'embed' or 'linear' is supported: {input_layer}")

        self.normalize_before = normalize_before
        if self.normalize_before:
            self.after_norm = LayerNorm(attention_dim)
        if use_output_layer:
            self.output_layer = torch.nn.Linear(attention_dim, vocab_size)
        else:
            self.output_layer = None

        self._output_size_bf_softmax = attention_dim
        # Must set by the inheritance
        self.decoders = None

    def forward(
        self,
        hs_pad: torch.Tensor,
        hlens: torch.Tensor,
        ys_in_pad: torch.Tensor,
        ys_in_lens: torch.Tensor,
        return_hs: bool = False,
        return_all_hs: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward decoder.

        Args:
            hs_pad: encoded memory, float32  (batch, maxlen_in, feat)
            hlens: (batch)
            ys_in_pad:
                input token ids, int64 (batch, maxlen_out)
                if input_layer == "embed"
                input tensor (batch, maxlen_out, #mels) in the other cases
            ys_in_lens: (batch)
            return_hs: (bool) whether to return the last hidden output
                                  before output layer
            return_all_hs: (bool) whether to return all the hidden intermediates
        Returns:
            (tuple): tuple containing:

            x: decoded token score before softmax (batch, maxlen_out, token)
                if use_output_layer is True,
            olens: (batch, )
        """
        tgt = ys_in_pad
        # tgt_mask: (B, 1, L)
        tgt_mask = (~make_pad_mask(ys_in_lens)[:, None, :]).to(tgt.device)
        # m: (1, L, L)
        m = subsequent_mask(tgt_mask.size(-1), device=tgt_mask.device).unsqueeze(0)
        # tgt_mask: (B, L, L)
        tgt_mask = tgt_mask & m

        memory = hs_pad
        memory_mask = (~make_pad_mask(hlens, maxlen=memory.size(1)))[:, None, :].to(
            memory.device
        )
        # Padding for Longformer
        if memory_mask.shape[-1] != memory.shape[1]:
            padlen = memory.shape[1] - memory_mask.shape[-1]
            memory_mask = torch.nn.functional.pad(
                memory_mask, (0, padlen), "constant", False
            )

        x = self.embed(tgt)
        intermediate_outs = []
        for layer_idx, decoder_layer in enumerate(self.decoders):
            x, tgt_mask, memory, memory_mask = decoder_layer(
                x, tgt_mask, memory, memory_mask
            )
            if return_all_hs:
                intermediate_outs.append(x)
        if self.normalize_before:
            x = self.after_norm(x)
        if return_hs:
            hidden = x
        if self.output_layer is not None:
            x = self.output_layer(x)

        olens = tgt_mask.sum(1)
        if return_hs:
            return (x, hidden), olens
        elif return_all_hs:
            return (x, intermediate_outs), olens
        return x, olens

    def forward_one_step(
        self,
        tgt: torch.Tensor,
        tgt_mask: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor = None,
        *,
        cache: List[torch.Tensor] = None,
        return_hs: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward one step.

        Args:
            tgt: input token ids, int64 (batch, maxlen_out)
            tgt_mask: input token mask,  (batch, maxlen_out)
                      dtype=torch.uint8 in PyTorch 1.2-
                      dtype=torch.bool in PyTorch 1.2+ (include 1.2)
            memory: encoded memory, float32  (batch, maxlen_in, feat)
            memory_mask: encoded memory mask (batch, 1, maxlen_in)
            cache: cached output list of (batch, max_time_out-1, size)
            return_hs: dec hidden state corresponding to ys,
                used for searchable hidden ints
        Returns:
            y, cache: NN output value and cache per `self.decoders`.
            y.shape` is (batch, maxlen_out, token)
        """
        x = self.embed(tgt)
        if cache is None:
            cache = [None] * len(self.decoders)
        new_cache = []
        for c, decoder in zip(cache, self.decoders):
            x, tgt_mask, memory, memory_mask = decoder(
                x, tgt_mask, memory, memory_mask, cache=c
            )
            new_cache.append(x)

        if self.normalize_before:
            y = self.after_norm(x[:, -1])
        else:
            y = x[:, -1]
        if return_hs:
            hidden = y
        if self.output_layer is not None:
            y = torch.log_softmax(self.output_layer(y), dim=-1)

        if return_hs:
            return (y, hidden), new_cache
        return y, new_cache

    def score(self, ys, state, x, return_hs=False):
        """Score."""
        ys_mask = subsequent_mask(len(ys), device=x.device).unsqueeze(0)
        if return_hs:
            (logp, hs), state = self.forward_one_step(
                ys.unsqueeze(0),
                ys_mask,
                x.unsqueeze(0),
                cache=state,
                return_hs=return_hs,
            )
            return logp.squeeze(0), hs, state
        else:
            logp, state = self.forward_one_step(
                ys.unsqueeze(0),
                ys_mask,
                x.unsqueeze(0),
                cache=state,
                return_hs=return_hs,
            )
            return logp.squeeze(0), state

    def batch_score(
        self,
        ys: torch.Tensor,
        states: List[Any],
        xs: torch.Tensor,
        return_hs: bool = False,
    ) -> Tuple[torch.Tensor, List[Any]]:
        """Score new token batch.

        Args:
            ys (torch.Tensor): torch.int64 prefix tokens (n_batch, ylen).
            states (List[Any]): Scorer states for prefix tokens.
            xs (torch.Tensor):
                The encoder feature that generates ys (n_batch, xlen, n_feat).


        Returns:
            tuple[torch.Tensor, List[Any]]: Tuple of
                batchfied scores for next token with shape of `(n_batch, n_vocab)`
                and next state list for ys.

        """
        # merge states
        n_batch = len(ys)
        n_layers = len(self.decoders)
        if states[0] is None:
            batch_state = None
        else:
            # transpose state of [batch, layer] into [layer, batch]
            batch_state = [
                torch.stack([states[b][i] for b in range(n_batch)])
                for i in range(n_layers)
            ]

        # batch decoding
        ys_mask = subsequent_mask(ys.size(-1), device=xs.device).unsqueeze(0)
        if return_hs:
            (logp, hs), states = self.forward_one_step(
                ys, ys_mask, xs, cache=batch_state, return_hs=return_hs
            )
        else:
            logp, states = self.forward_one_step(
                ys, ys_mask, xs, cache=batch_state, return_hs=return_hs
            )

        # transpose state of [layer, batch] into [batch, layer]
        state_list = [[states[i][b] for i in range(n_layers)] for b in range(n_batch)]
        if return_hs:
            return (logp, hs), state_list
        return logp, state_list


class BlockTransformerDecoder(BaseTransformerDecoder):
    @typechecked
    def __init__(
        self,
        vocab_size: int,
        encoder_output_size: int,
        attention_heads: int = 4,
        linear_units: int = 2048,
        num_contexter_blocks: int = 4,
        num_merger_blocks: int = 2,
        block_size: int = 3,
        dropout_rate: float = 0.1,
        positional_dropout_rate: float = 0.1,
        ffn_activation_type: str = "swish",
        self_attention_dropout_rate: float = 0.0,
        src_attention_dropout_rate: float = 0.0,
        input_layer: str = "embed",
        use_output_layer: bool = True,
        pos_enc_class=PositionalEncoding,
        normalize_before: bool = True,
        concat_after: bool = False,
        layer_drop_rate: float = 0.0,
    ):
        super().__init__(
            vocab_size=vocab_size,
            encoder_output_size=encoder_output_size,
            dropout_rate=dropout_rate,
            positional_dropout_rate=positional_dropout_rate,
            input_layer=input_layer,
            use_output_layer=use_output_layer,
            pos_enc_class=pos_enc_class,
            normalize_before=normalize_before,
        )

        attention_dim = encoder_output_size
        activation = get_activation(ffn_activation_type)
        
        self.num_contexter_blocks = num_contexter_blocks
        self.text_encoder = repeat(
            num_contexter_blocks,
            lambda lnum: BlockDecoderLayer(
                attention_dim,
                MultiHeadedAttention(
                    attention_heads, attention_dim, self_attention_dropout_rate
                ),
                None,
                None,
                PositionwiseFeedForward(attention_dim, linear_units, dropout_rate, activation),
                None,
                dropout_rate,
                normalize_before,
                True,
                concat_after,
            ),
            layer_drop_rate,
        )
        
        assert block_size > 0, f"`block_size` cannot be less than 1"
        
        self.num_merger_blocks = num_merger_blocks
        self.block_size = block_size
        
        self.merger = repeat(
            num_merger_blocks,
            lambda lnum: BlockDecoderLayer(
                attention_dim,
                MultiHeadedAttention(
                    attention_heads, attention_dim, self_attention_dropout_rate
                ),
                MultiHeadedAttention(
                    attention_heads, attention_dim, src_attention_dropout_rate
                ),
                MultiHeadedAttention(
                    attention_heads, attention_dim, self_attention_dropout_rate
                ),
                PositionwiseFeedForward(attention_dim, linear_units, dropout_rate, activation),
                None,
                dropout_rate,
                normalize_before,
                False,
                concat_after,
            ),
            layer_drop_rate,
        )
        
        self.vocab_size = vocab_size
        
    def forward(
        self,
        hs_pad: torch.Tensor,
        hlens: torch.Tensor,
        ys_in_pad: torch.Tensor,
        ys_in_lens: torch.Tensor,
        return_hs: bool = False,
        return_all_hs: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward decoder.

        Args:
            hs_pad: encoded memory, float32  (batch, maxlen_in, feat)
            hlens: (batch)
            ys_in_pad:
                input token ids, int64 (batch, maxlen_out)
                if input_layer == "embed"
                input tensor (batch, maxlen_out, #mels) in the other cases
            ys_in_lens: (batch)
            return_hs: (bool) whether to return the last hidden output
                                  before output layer
            return_all_hs: (bool) whether to return all the hidden intermediates
        Returns:
            (tuple): tuple containing:

            x: decoded token score before softmax (batch, maxlen_out, token)
                if use_output_layer is True,
            olens: (batch, )
        """
        
        # STAGE 1: Generating text context using text-encoder
        tgt = ys_in_pad
        ys_mask = (~make_pad_mask(ys_in_lens)[:, None, :]).to(tgt.device)
        m = subsequent_mask(ys_mask.size(-1), device=ys_mask.device).unsqueeze(0)
        context_mask = ys_mask & m
        
        context = self.embed(tgt)
        for layer_idx, decoder_layer in enumerate(self.text_encoder):
            context, context_mask, _, _ = decoder_layer(
                context, context_mask
            )
        
        # STAGE 2: merging all contexts
        memory = hs_pad
        memory_mask = (~make_pad_mask(hlens, maxlen=memory.size(1)))[:, None, :].to(
            memory.device
        )
        
        x = self.embed(tgt)
        b,t,d = x.shape
        x = x.unfold(-2, self.block_size, 1).permute(0,1,3,2).reshape((b,-1,d))
        
        m = block_mask(x.size(-2), block_size=self.block_size, device=ys_mask.device).unsqueeze(0)
        m2 = subsequent_mask(x.size(-2), device=ys_mask.device).unsqueeze(0)
        m = m & m2
        
        ys_mask_2 = (~make_pad_mask(ys_in_lens*self.block_size)[:, None, :]).to(tgt.device)
        ys_mask_2 = ys_mask_2[:, :, :x.size(-2)]
        tgt_mask = ys_mask_2 & m
        
        context_mask_with_block = context_mask.repeat((1,1,self.block_size)).view(b,-1,t)
        context_mask_with_block = context_mask_with_block[:, :x.size(-2)]
        
        intermediate_outs = []
        for layer_idx, merger_layer in enumerate(self.merger):
            x, tgt_mask, memory, memory_mask = merger_layer(
                x, tgt_mask, memory, memory_mask, context, context_mask_with_block
            )
            if return_all_hs:
                intermediate_outs.append(x)
        
        if self.normalize_before:
            x = self.after_norm(x)
            
        if return_hs:
            hidden = x

        if self.output_layer is not None:
            x = self.output_layer(x)
        
        olens = context_mask.sum(1)
        if return_hs:
            return (x, hidden), olens
        elif return_all_hs:
            return (x, intermediate_outs), olens
        
        return x, olens
    
    def batch_score(
        self,
        ys: torch.Tensor,
        states: List[Any],
        xs: torch.Tensor,
        return_hs: bool = False,
    ) -> Tuple[torch.Tensor, List[Any]]:
        """Score new token batch.

        Args:
            ys (torch.Tensor): torch.int64 prefix tokens (n_batch, ylen).
            states (List[Any]): Scorer states for prefix tokens.
            xs (torch.Tensor):
                The encoder feature that generates ys (n_batch, xlen, n_feat).

        Returns:
            tuple[torch.Tensor, List[Any]]: Tuple of
                batchfied scores for next token with shape of `(n_batch, n_vocab)`
                and next state list for ys.

        """
        n_batch = len(ys)
        if self.inference_strategy in ["v1", "v3"]:
            # cache is not needed for merger as we make use of only first position in v1 and all positions in v2
            n_layers = len(self.text_encoder)
        else:
            n_layers = len(self.text_encoder) + len(self.merger)

        
        if states[0] is None:
            batch_state = None
        else:
            # transpose state of [batch, layer] into [layer, batch]
            batch_state = [
                torch.stack([states[b][i] for b in range(n_batch)])
                for i in range(n_layers)
            ]
        
        # batch decoding
        ys_mask = subsequent_mask(ys.size(-1), device=xs.device).unsqueeze(0)
        if return_hs:
            raise NotImplementedError('This is not implemented yet')
            (logp, hs), states = self.forward_one_block(
                ys, ys_mask, xs, block_size=self.block_size, cache=batch_state, return_hs=return_hs
            )
        else:
            logp, states = self.forward_one_block(
                ys, ys_mask, xs, block_size=self.block_size, cache=batch_state, return_hs=return_hs
            )

        # transpose state of [layer, batch] into [batch, layer]
        state_list = [[states[i][b] for i in range(n_layers)] for b in range(n_batch)] 
        if return_hs:
            raise NotImplementedError('This is not implemented yet')
            return (logp, hs), state_list
        return logp, state_list

    def forward_one_block(
        self,
        ys: torch.Tensor,
        ys_mask: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor = None,
        block_size: int = 1,
        *,
        cache: List[torch.Tensor] = None,
        return_hs: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward one step.

        Args:
            ys: input token ids, int64 (batch, maxlen_out)
            ys_mask: input token mask,  (batch, maxlen_out)
                      dtype=torch.uint8 in PyTorch 1.2-
                      dtype=torch.bool in PyTorch 1.2+ (include 1.2)
            memory: encoded memory, float32  (batch, maxlen_in, feat)
            memory_mask: encoded memory mask (batch, 1, maxlen_in)
            cache: cached output list of (batch, max_time_out-1, size)
            return_hs: dec hidden state corresponding to ys,
                used for searchable hidden ints
        Returns:
            y, cache: NN output value and cache per `self.decoders`.
            y.shape` is (batch, maxlen_out, token)
        """
        n_context_layers = len(self.text_encoder)
        n_merger_layers = len(self.merger)
        curr_ind =  (ys.size(1) - 1) % self.block_size
        
        if self.inference_strategy == "v1":
            n_layers = n_context_layers
            # Update cache by doing a forward pass through text-encoder
            
            if ys.size(1) > 1 and ys.size(1) <= self.block_size:
                # For the first block, we need the text encoder to not change
                new_cache = cache 
                x = new_cache[-1]
            else:
                if ys.size(1) == 1:
                    # For the first token, we need to force it to update it.
                    x = self.embed(ys)
                else:
                    x = self.embed(ys[:, :-self.block_size+1])
                if cache is None:
                    cache = [None] * n_layers
                    
                new_cache = []
                for c, decoder_layer in zip(cache, self.text_encoder):
                    # Since we have cache, we dont need to use the masks
                    x, _, _, _ = decoder_layer(
                        x, None, cache=c
                    )
                    new_cache.append(x)
            
            context = x
            x = self.embed(ys[:, -self.block_size:])
            tgt_mask = subsequent_mask(x.size(1), device=x.device).unsqueeze(0)
            # We dont need context_mask here, since all tokens within the block rely on the full context
            for decoder_layer in self.merger:
                x, _, memory, _ = decoder_layer(
                    x, tgt_mask, memory, None, context, None
                )
            
            # Always pick the last state
            x = x[:, -1]
            
            if return_hs:
                hidden = x
            if self.normalize_before:
                x = self.after_norm(x)
            if self.output_layer is not None:
                y = torch.log_softmax(self.output_layer(x), dim=-1)
            
        elif self.inference_strategy == "v2":
            n_layers = n_context_layers + n_merger_layers
            if curr_ind != 0:
                # Reuse cache from previous run for text-encoder
                new_cache = cache[:n_context_layers]
            else:
                # Update cache first, by doing a forward pass through text-encoder
                x = self.embed(ys)
                if cache is None:
                    cache = [None] * n_layers
                else:
                    cache = cache[:n_context_layers] + [None] * n_merger_layers
                new_cache = []
                for c, decoder_layer in zip(cache[:n_context_layers], self.text_encoder):
                    x, ys_mask, _, _ = decoder_layer(
                        x, ys_mask, block_size=self.block_size, cache=c
                    )
                    new_cache.append(x)
            
            # Use the output of text-encoder (last entry in `new_cache`) as context C
            context = new_cache[-1]
            x = self.embed(ys[:, -(curr_ind+1):])
            tgt_mask = subsequent_mask(x.size(1), device=x.device).unsqueeze(0)
            
            for c, decoder_layer in zip(cache[n_context_layers:], self.merger):
                x, tgt_mask, memory, _ = decoder_layer(
                    x, tgt_mask, memory, None, context, None, cache=c
                )
                new_cache.append(x)
            
            # Always pick the last state
            x = x[:, -1]
            
            if return_hs:
                hidden = x
            if self.normalize_before:
                x = self.after_norm(x)
            if self.output_layer is not None:
                y = torch.log_softmax(self.output_layer(x), dim=-1)
            
        elif self.inference_strategy == "v3":
            # Although caching at the merger is possible here, we find the corresponding book keeping nullifies any latency improvements. 
            n_layers = n_context_layers
            # Update cache by doing a forward pass through text-encoder
            x = self.embed(ys)
            if cache is None:
                cache = [None] * n_layers
                
            new_cache = []
            for c, decoder_layer in zip(cache, self.text_encoder):
                x, ys_mask, _, _ = decoder_layer(
                    x, ys_mask, cache=c
                )
                new_cache.append(x)
            
            context = x
            x_out = None
            tokens_to_merger = min(self.block_size, ys.size(1))
            for t in range(1, tokens_to_merger+1):
                x = self.embed(ys[:, -t:])
                tgt_mask = subsequent_mask(x.size(1), device=x.device).unsqueeze(0)
                for decoder_layer in self.merger:
                    # We dont need context_mask here, since appropriate contexts are explicitly selected.
                    if t == 1:
                        x, _, memory, _ = decoder_layer(
                            x, tgt_mask, memory, None, context, None
                        )
                    else:
                        x, _, memory, _ = decoder_layer(
                            x, tgt_mask, memory, None, context[:, :-(t-1)], None
                        )
                
                if x_out == None:
                    x_out = x
                else:
                    x_out = torch.cat((x_out, x[:, -1:]), dim=-2) 
                    
            x = x_out
            
            if return_hs:
                hidden = x_out
            if self.normalize_before:
                x = self.after_norm(x)
            if self.output_layer is not None:
                # y = torch.log_softmax(self.output_layer(x).mean(-2), dim=-1)
                x = torch.softmax(self.output_layer(x), dim=-1).mean(-2)
                y = torch.log(x)
        else:
            raise NotImplementedError(f'Unknown inference strategy mentioned: {self.inference_strategy}')
        
        if return_hs:
            return (y, hidden), new_cache
        return y, new_cache