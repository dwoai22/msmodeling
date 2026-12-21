# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

from typing import Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..model_config import MlaConfig
from ..parallel_group import ParallelGroup
from .glm5 import Glm5SparseAttention
from .mla import DeepseekSparseAttentionIndexer, MultiheadLatentAttentionTensorCast
from .utils import get_partial_sharded

if TYPE_CHECKING:
    from ..parallel_group import ParallelGroupManager


def ssmax_scale(log_positions: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-head scalable-softmax query factor ``s * log(pos + 1) + b`` as ``[tokens, heads, 1]``."""
    return log_positions.to(s.dtype)[:, None, None] * s[:, None] + b[:, None]


class MistralLarge4SparseAttention(Glm5SparseAttention):
    """Mistral Large 4 sparse MLA, following vllm-ascend's ``AscendMistralMLAAttention``.

    GLM-5 index sharing is inherited. On top of it this models:

    * no q-LoRA: the indexer query is ``wq_b(LayerNorm(hidden))``;
    * NoPE layers: no RoPE, and the query and latent KV are zero-padded to the
      RoPE width so the SFA cache keeps one layout;
    * KV-sharing layers: no ``kv_a`` projection or cache write, attending to the
      source layer's latent cache;
    * scalable softmax (SSMax) on the MLA and indexer queries.

    The model passes ``log_positions`` (``log(position + 1)`` per token) with
    every call. Its prolog hook has no kwargs, so ``forward`` keeps it on the
    module for the duration of the call.
    """

    def __init__(
        self,
        mla_config: MlaConfig,
        mla_module: torch.nn.Module,
        tp_group: ParallelGroup,
        decode_only: bool = False,
        parallel_group_manager: Optional["ParallelGroupManager"] = None,
    ):
        # Shared index layers own no indexer, so DeepseekSparseAttention.__init__ does not apply.
        MultiheadLatentAttentionTensorCast.__init__(
            self, mla_config, mla_module, tp_group, decode_only, parallel_group_manager=parallel_group_manager
        )
        inner_indexer = self._inner.indexer
        self.indexer = (
            None if inner_indexer is None else DeepseekSparseAttentionIndexer(inner_indexer, split_bf16=False)
        )
        self.topk_limit = self._inner.config.topk_limit
        self.use_rope = self._inner.use_rope
        self.kv_source_layer_idx = self._inner.kv_source_layer_idx
        self.ssmax_s, self.ssmax_b = (
            get_partial_sharded(param.data, tp_group.world_size, tp_group.rank_in_group)
            for param in (self._inner.ssmax_s, self._inner.ssmax_b)
        )
        self._log_positions: Optional[torch.Tensor] = None

    @property
    def shares_kv(self) -> bool:
        return self.kv_source_layer_idx != self.layer_idx

    def _use_mlapo_fusion(self) -> bool:
        # MLAPO assumes q-LoRA and RoPE on every layer; vllm-ascend prepares this query unfused.
        return False

    def forward(
        self, hidden_states, position_embeddings, attention_mask, kv_cache_unused=None, attention_meta=None, **kwargs
    ):
        if "log_positions" not in kwargs:
            raise ValueError("Mistral Large 4 attention requires log_positions for SSMax")
        caches = kwargs.get("kv_cache_by_layers")
        if self.shares_kv and caches:
            if self.kv_source_layer_idx not in caches:
                raise ValueError(
                    f"Mistral Large 4 layer {self.layer_idx} shares the KV cache of layer "
                    f"{self.kv_source_layer_idx}, which is not on this pipeline stage"
                )
            kwargs["kv_cache_by_layers"] = {**caches, self.layer_idx: caches[self.kv_source_layer_idx]}
        self._log_positions = kwargs.pop("log_positions")
        try:
            return super().forward(
                hidden_states, position_embeddings, attention_mask, kv_cache_unused, attention_meta, **kwargs
            )
        finally:
            self._log_positions = None

    @torch.no_grad()
    def _compute_mla_prolog(self, hidden_states_view, cos, sin, *, is_decode_values=None):
        rope = self.qk_rope_head_dim
        q = self.q_proj(hidden_states_view).view(-1, self._num_heads_per_rank, self.qk_head_dim)
        if self.use_rope:
            q_nope, q_rope = q.split([self.qk_head_dim - rope, rope], dim=-1)
            q_rope = torch.ops.tensor_cast.apply_rope_single(q_rope, cos, sin, True, False)
            q = torch.cat((q_nope, q_rope), dim=-1)
        else:
            q = F.pad(q, (0, rope))
        q = q * ssmax_scale(self._log_positions, self.ssmax_s, self.ssmax_b)
        qa_normed = hidden_states_view.new_empty((hidden_states_view.shape[0], 0))
        if self.shares_kv:
            # The source layer already projected and cached this step's latent KV;
            # a view of matching shape stands in for the rows the kernel reads.
            kv_c, k_rope = hidden_states_view[:, : self.kv_lora_rank + rope].split([self.kv_lora_rank, rope], dim=-1)
            return q, kv_c, k_rope, qa_normed
        kv = self.kv_a_proj_with_mqa(hidden_states_view)
        if not self.use_rope:
            kv = F.pad(kv, (0, rope))
        kv_c, k_rope = kv.split([self.kv_lora_rank, rope], dim=-1)
        kv_c = torch.ops.tensor_cast.rms_norm(kv_c, self.kv_a_layernorm.weight, self.kv_a_layernorm.variance_epsilon)
        if self.use_rope:
            k_rope = torch.ops.tensor_cast.apply_rope_single(k_rope, cos, sin, True, False)
        return q, kv_c, k_rope, qa_normed

    def _write_unfused_mla_cache(self, kv, rope, cache, slots, pcp_slots=None, already_global=False):
        if not self.shares_kv:
            super()._write_unfused_mla_cache(kv, rope, cache, slots, pcp_slots, already_global)

    def _run_sparse_attention_indexer(
        self, hidden_states, qa_normed, position_embeddings, attention_meta=None, **kwargs
    ):
        if self.indexer is None:
            return super()._run_sparse_attention_indexer(
                hidden_states, qa_normed, position_embeddings, attention_meta, **kwargs
            )
        norm = self.indexer.q_input_norm
        qa = torch.ops.tensor_cast.layer_norm(
            hidden_states.reshape(-1, hidden_states.shape[-1]), norm.weight, norm.bias, norm.eps
        )
        caches = kwargs.get("indexer_cache_by_layers")
        return self.indexer(
            hidden_states,
            qa,
            position_embeddings,
            caches[self.layer_idx] if caches else None,
            attention_meta,
            query_scale=ssmax_scale(self._log_positions, self.indexer.ssmax_s, self.indexer.ssmax_b),
        )

    def _get_backend_kwargs(self, pre_attn_out) -> dict:
        return {"topk_limit": self.topk_limit, "topk_indices": pre_attn_out}
