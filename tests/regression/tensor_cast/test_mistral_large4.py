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

"""Regression tests for the Mistral Large 4 sparse-MLA adaptation."""

import unittest
from collections import Counter

import torch
from tensor_cast.core.input_generator import generate_inputs, kv_cache_excluded_layer_indices, RequestInfo
from tensor_cast.core.quantization.config import QuantConfig
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.layers.mistral_large4 import MistralLarge4SparseAttention
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.builtin_model.mistral_large4 import (
    resolve_mistral_large4_quant_config,
    text_config_from_dict,
)

from .conftest import get_session_hf_config, get_session_model

MODEL_ID = "mistralai/Mistral-Large-4-1T-A52B"
# Layer 39 is the first layer that reads another layer's (35) latent KV cache;
# it also covers NoPE layers (3, 7, ...) and shared-index layers (17, 18, ...).
NUM_LAYERS = 40


class TestMistralLarge4Config(unittest.TestCase):
    def test_multimodal_config_loads_as_text_config(self):
        config = get_session_hf_config(MODEL_ID)
        self.assertEqual(config.model_type, "mistral_large4_text")
        self.assertIsNone(config.q_lora_rank)
        self.assertEqual(config.topk_limit, 2048)
        self.assertEqual(config.quantization_config["quant_method"], "fp8")
        self.assertFalse(hasattr(config, "vision_config"))
        self.assertEqual([i for i in range(72) if not config.layer_uses_rope(i)], list(range(3, 72, 4)))
        self.assertEqual([i for i in range(72) if config.kv_source_layer(i) != i], list(range(39, 72, 4)))
        self.assertEqual(sum(not config.layer_has_indexer(i) for i in range(72)), 28)

    def test_text_config_round_trips(self):
        config = get_session_hf_config(MODEL_ID)
        self.assertEqual(text_config_from_dict(config.to_dict()).to_dict(), config.to_dict())

    def test_quant_resolver_keeps_latent_kv_projections_bf16(self):
        resolved = resolve_mistral_large4_quant_config(QuantConfig())
        self.assertIn("*.kv_a_proj_with_mqa", resolved.modules_to_not_convert)
        self.assertIn("*.kv_b_proj", resolved.modules_to_not_convert)


class TestMistralLarge4Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        user_input = UserInputConfig(
            model_id=MODEL_ID,
            num_queries=2,
            query_len=1,
            context_length=1024,
            device="TEST_DEVICE",
            num_hidden_layers_override=NUM_LAYERS,
        )
        cls.model = get_session_model(user_input)
        cls.inputs = generate_inputs(cls.model, [RequestInfo(query_len=1, seq_len=1024, concurrency=2, is_decode=True)])
        perf_model = AnalyticPerformanceModel(TEST_DEVICE)
        with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
            cls.model.forward(**cls.inputs)
        cls.op_counts = Counter(str(event.op_invoke_info.func) for event in runtime.event_list)
        cls.total_time_s = runtime.total_execution_time_s()[perf_model.name]
        cls.mm_weight_shapes = Counter(
            tuple(event.op_invoke_info.args[1].shape)
            for event in runtime.event_list
            if str(event.op_invoke_info.func) == "aten.mm.default"
        )

    def test_attention_is_patched_on_every_layer(self):
        attentions = [m for m in self.model.modules() if isinstance(m, MistralLarge4SparseAttention)]
        self.assertEqual(len(attentions), NUM_LAYERS)
        self.assertEqual(
            [m.layer_idx for m in attentions if m.indexer is None], [17, 18, 21, 22, 25, 26, 29, 30, 33, 34, 37, 38]
        )

    def test_decode_op_counts_follow_layer_layout(self):
        self.assertGreater(self.total_time_s, 0)
        self.assertEqual(self.op_counts["tensor_cast.mla_sparse_attention.default"], NUM_LAYERS)
        # Shared-index layers reuse the previous layer's top-k.
        self.assertEqual(self.op_counts["tensor_cast.dsa_indexer.default"], NUM_LAYERS - 12)
        # Layer 39 does not write the latent cache; 28 indexer layers write theirs.
        self.assertEqual(self.op_counts["tensor_cast.siso_reshape_and_cache.default"], (NUM_LAYERS - 1) + 28)
        self.assertEqual(self.op_counts["tensor_cast.moe_gating_top_k_softmax.default"], NUM_LAYERS - 1)
        # 30 RoPE layers own kv_a; 9 NoPE layers do (layer 39 shares layer 35's cache).
        self.assertEqual(self.mm_weight_shapes[(6144, 576)], 30)
        self.assertEqual(self.mm_weight_shapes[(6144, 512)], 9)

    def test_kv_sharing_layer_is_excluded_from_cache_accounting(self):
        excluded = kv_cache_excluded_layer_indices(self.model)
        self.assertEqual({i for i in excluded if i < NUM_LAYERS}, {39})
