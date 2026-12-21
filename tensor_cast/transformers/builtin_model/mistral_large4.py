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

"""Mistral Large 4 text model (``mistralai/Mistral-Large-4-1T-A52B``).

The architecture is DeepSeek-V3-shaped MLA + MoE with DSA sparse attention,
plus NoPE layers, cross-layer KV sharing, IndexShare and scalable softmax; see
``tensor_cast.layers.mistral_large4``. Transformers has no ``mistral_large4``
model, so the modules below are shape placeholders: attention is replaced by
the profile's MLA class and the MoE by TensorCast's fused MoE.

vllm-ascend serves the text model only (vision weights are dropped), so the
official multimodal ``config.json`` is loaded as its ``text_config``.
"""

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, DeepseekV3Config
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3MLP,
    DeepseekV3MoE,
    DeepseekV3PreTrainedModel,
    DeepseekV3RMSNorm,
    DeepseekV3RotaryEmbedding,
)

from ...layers.mistral_large4 import MistralLarge4SparseAttention
from ..custom_model_registry import ModelProfile, register_config_loader, register_model_profile

_HUB_REPO_PREFIX = "mistralai/Mistral-Large-4"


def resolve_mistral_large4_quant_config(quant_config):
    """Keep the latent KV projections BF16, as vllm-ascend does for every checkpoint format.

    Quantized MLA attention is the exception for ``kv_b_proj``: its W_UK/W_UV are quantized.
    """
    patterns = ["*.kv_a_proj_with_mqa"]
    if not any(config is not None for config in quant_config.attention_configs.values()):
        patterns.append("*.kv_b_proj")
    excluded = list(quant_config.modules_to_not_convert or [])
    quant_config.modules_to_not_convert = excluded + [p for p in patterns if p not in excluded]
    return quant_config


register_model_profile(
    ModelProfile(
        model_type="mistral_large4_text",
        moe_module_name="MistralLarge4MoE",
        moe_num_experts_key="n_routed_experts",
        moe_gate_returns_raw_logits=True,
        mla_module_name="MistralLarge4Attention",
        mla_module_class_type=MistralLarge4SparseAttention,
        quant_config_resolver=resolve_mistral_large4_quant_config,
    )
)


class MistralLarge4TextConfig(DeepseekV3Config):
    """Per-layer fields keep their checkpoint names, one entry per layer.

    ``no_rope_layers``: 1 for RoPE, 0 for NoPE; ``kv_source_layers``: the layer
    whose latent KV cache a layer reads; ``indexer_types``: ``full`` or ``shared``.
    """

    model_type = "mistral_large4_text"

    def __init__(self, topk_limit: Optional[int] = None, q_lora_rank: Optional[int] = None, **kwargs):
        index_topk = kwargs.pop("index_topk", None)
        # Every layer is "indexed_attention", which Transformers' layer-type validator rejects.
        kwargs.pop("layer_types", None)
        super().__init__(q_lora_rank=q_lora_rank, **kwargs)
        self.topk_limit = index_topk if index_topk is not None else topk_limit

    def layer_uses_rope(self, layer_idx: int) -> bool:
        flags = getattr(self, "no_rope_layers", None)
        return flags is None or bool(flags[layer_idx])

    def kv_source_layer(self, layer_idx: int) -> int:
        sources = getattr(self, "kv_source_layers", None)
        return layer_idx if sources is None else int(sources[layer_idx])

    def layer_has_indexer(self, layer_idx: int) -> bool:
        types = getattr(self, "indexer_types", None)
        return types is None or types[layer_idx] == "full"


class MistralLarge4Indexer(nn.Module):
    """DSA lightning indexer with its own query norm (there is no q-LoRA to share)."""

    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        # The indexer drops RoPE on NoPE layers too.
        self.qk_rope_head_dim = config.qk_rope_head_dim if config.layer_uses_rope(layer_idx) else 0
        self.topk_limit = config.topk_limit
        self.q_input_norm = nn.LayerNorm(config.hidden_size)
        self.wq_b = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.weights_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.ssmax_s = nn.Parameter(torch.empty(self.num_heads))
        self.ssmax_b = nn.Parameter(torch.empty(self.num_heads))


class MistralLarge4Attention(nn.Module):
    """MLA without q-LoRA; replaced by ``MistralLarge4SparseAttention``."""

    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.use_rope = config.layer_uses_rope(layer_idx)
        self.kv_source_layer_idx = config.kv_source_layer(layer_idx)
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = None
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        # NoPE layers spend the whole query/key head on content.
        self.qk_nope_head_dim = config.qk_nope_head_dim if self.use_rope else self.qk_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        # KV-sharing layers attend to their source layer's latent cache and own no kv_a weights.
        self.kv_a_proj_with_mqa = None
        self.kv_a_layernorm = None
        if self.kv_source_layer_idx == layer_idx:
            rope_width = self.qk_rope_head_dim if self.use_rope else 0
            self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, self.kv_lora_rank + rope_width, bias=False)
            self.kv_a_layernorm = DeepseekV3RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)
        self.ssmax_s = nn.Parameter(torch.empty(self.num_heads))
        self.ssmax_b = nn.Parameter(torch.empty(self.num_heads))
        self.indexer = MistralLarge4Indexer(config, layer_idx) if config.layer_has_indexer(layer_idx) else None

    def forward(self, *args, **kwargs):
        raise NotImplementedError("MistralLarge4Attention must be replaced by MistralLarge4SparseAttention")


class MistralLarge4TopkRouter(nn.Module):
    """Softmax router; returns raw logits so TensorCast emits the fused softmax top-k."""

    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.view(-1, hidden_states.shape[-1]), self.weight)


class MistralLarge4MoE(DeepseekV3MoE):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__(config)
        self.gate = MistralLarge4TopkRouter(config)
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob


class MistralLarge4DecoderLayer(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = MistralLarge4Attention(config, layer_idx)
        self.mlp = MistralLarge4MoE(config) if layer_idx >= config.first_k_dense_replace else DeepseekV3MLP(config)
        self.input_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, prev_topk_indices=None, **kwargs):
        """Return the hidden states and the top-k indices a following shared-index layer reuses."""
        attn_output, _, topk_indices = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=None,
            prev_topk_indices=prev_topk_indices,
            **kwargs,
        )
        hidden_states = hidden_states + attn_output
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, topk_indices


class MistralLarge4Model(DeepseekV3PreTrainedModel):
    config_class = MistralLarge4TextConfig
    config: MistralLarge4TextConfig

    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [MistralLarge4DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV3RotaryEmbedding(config=config)
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        del use_cache, return_dict
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        # Scalable softmax scales every query by a function of log(position + 1).
        log_positions = torch.log(position_ids.float() + 1).reshape(-1)
        topk_indices = None
        for layer in self.layers:
            hidden_states, topk_indices = layer(
                hidden_states,
                position_embeddings,
                prev_topk_indices=topk_indices,
                position_ids=position_ids,
                log_positions=log_positions,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states))


def text_config_from_dict(config_dict: dict) -> MistralLarge4TextConfig:
    """Build the text config from a ``mistral_large4`` (multimodal) or text-only config dict."""
    if config_dict.get("model_type") != "mistral_large4":
        return MistralLarge4TextConfig.from_dict(config_dict)
    text = dict(config_dict["text_config"])
    for key in ("quantization_config", "dtype", "torch_dtype"):
        if key in config_dict:
            text.setdefault(key, config_dict[key])
    return MistralLarge4TextConfig.from_dict(text)


def _load_config_source(source) -> Optional[MistralLarge4TextConfig]:
    if source.is_local_path:
        path = Path(source.model_id)
        path = path / "config.json" if path.is_dir() else path
        if not path.is_file() or path.suffix.lower() != ".json":
            return None
    elif source.model_id.startswith(_HUB_REPO_PREFIX):
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(source.model_id, "config.json"))
    else:
        return None
    config_dict = json.loads(path.read_text(encoding="utf-8"))
    if config_dict.get("model_type") != "mistral_large4":
        return None
    return text_config_from_dict(config_dict)


register_config_loader("mistral_large4", _load_config_source)
AutoConfig.register(MistralLarge4TextConfig.model_type, MistralLarge4TextConfig, exist_ok=True)
AutoModel.register(MistralLarge4TextConfig, MistralLarge4Model, exist_ok=True)
