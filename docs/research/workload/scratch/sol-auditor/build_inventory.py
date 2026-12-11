#!/usr/bin/env python3
"""Generate verified sol_custom_tasks_inventory.json from pinned SOL-ExecBench parquets (rev 63699402)."""

from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("/tmp/quant-audit.LIOiLYhx/d/data")
OUT_DIR = Path("/home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor")
SUBSETS = ["L1", "L2", "Quant", "FlashInfer-Bench"]

# Code-verified annotations for ALL 81 active custom tasks:
# key = (subset, name) -> (inferred_op_type, primary_purpose_category, secondary_purposes, main_purpose, notable_code_details)
ACTIVE_CUSTOM_ANNOTATIONS: dict[tuple[str, str], tuple[str, str, list[str], str, str]] = {
    # ── L1 (22 tasks) ────────────────────────────────────────────────────────
    ("L1", "001_attention_softmax_dropout_value_matmul_backward"): (
        "Attention (Backward)",
        "backward_saved_tensor_consistency",
        ["probability_simplex", "binary_mask_and_dropout_coupling", "scalar_binding"],
        "Generates mutually consistent forward-saved tensors for attention backward: softmax-normalized attn_weights, Bernoulli dropout_mask, scaled attn_weights_dropped = attn_weights * mask / (1 - p), plus fixed scalar attention_dropout=0.1.",
        "attention_dropout hardcoded to 0.1; attn_weights computed in FP32 then cast to BF16.",
    ),
    ("L1", "003_lm_head_projection_with_logit_slicing"): (
        "Linear/Projection",
        "weight_magnitude_scaling_only",
        [],
        "Applies 1/sqrt(hidden_size) scaling to projection weight alongside standard normal hidden_states; no discrete indices or structural invariants.",
        "Pure numerical range control; default _generate_heuristic_tensor._is_weight_matrix would also divide 'weight' by sqrt(fan_in).",
    ),
    ("L1", "008_expert_output_weighted_index_add_accumulation"): (
        "MoE (Scatter/Accumulate)",
        "bounded_index_and_routing",
        ["nonzero_init_anti_noop"],
        "Generates in-bounds scatter token_indices in [0, batch_seq_len) (allowing duplicates for top-k > 1) and initializes final_hidden_states with random non-zero values to detect no-op kernels.",
        "Explicit comment in get_inputs: 'Initialize accumulation buffer with random values (not zeros) to detect no-op'.",
    ),
    ("L1", "009_expert_token_scatter_with_weighted_forward_backward"): (
        "MoE (Backward)",
        "bounded_index_and_routing",
        ["backward_saved_tensor_consistency", "weight_magnitude_scaling"],
        "Generates unique sorted token_indices via randperm(batch_seq_len)[:num_tokens], couples forward SwiGLU saved tensors (gate_output = silu(w1_output), gated_output = gate_output * up_output), U(0,1) selected_weights, and 0.02-scaled MLP weights.",
        "Uses partial forward replay for SwiGLU intermediates while expert_output/up_output remain independent randn.",
    ),
    ("L1", "011_rotary_position_embedding"): (
        "Embedding/Positional (RoPE)",
        "positional_and_frequency_structure",
        ["scalar_binding"],
        "Generates sequential position_ids = arange(seq_len) broadcast across batch, Llama-3 frequency-scaled inv_freq (rope_theta=500000, factor=8.0, smooth wavelength interpolation), and scalar attention_scaling=1.0.",
        "Encodes exact Llama-3 RoPE scaling constants inside get_inputs.",
    ),
    ("L1", "017_moe_expert_swiglu_with_down_projection_backward"): (
        "MoE (Backward)",
        "backward_saved_tensor_consistency",
        ["weight_magnitude_scaling"],
        "Runs forward SwiGLU MLP pass (F.linear, sigmoid, silu, elementwise multiply) on 1/sqrt(fan_in)-scaled weights and activations to produce algebraically consistent saved backward intermediates (gate, gate_sigmoid, gate_silu, up, intermediate).",
        "Uses non-standard entrypoint name 'gen_inputs' (one of only 2 tasks in entire dataset).",
    ),
    ("L1", "018_fused_rope_with_qk_norm_and_kv_cache_update"): (
        "Attention / KV-Cache Update",
        "kv_cache_and_position_indexing",
        ["positional_and_frequency_structure", "norm_weight_init", "scalar_binding"],
        "Generates contiguous KV-cache write indices position_ids and cache_position = arange(cache_len, cache_len + seq_len), ones Q/K RMSNorm weights, analytical RoPE inv_freq (theta=1e7), and scalar rms_norm_eps=1e-6.",
        "Dense static KV cache [B, H_kv, max_pos=262144, D], NOT paged KV cache; reference updated in rev 63699402.",
    ),
    ("L1", "020_vision_patch_merger_spatial_shuffle_mlp"): (
        "Vision / MLP (Patch Merge)",
        "multimodal_grid_geometry",
        ["norm_weight_init", "weight_magnitude_scaling", "scalar_binding"],
        "Factorizes num_patches across num_grids into valid [T, H, W] grid_thw entries satisfying sum(T*H*W) == num_patches and H, W divisible by spatial_merge_size=2; also initializes ones/zeros LN params and 1/sqrt(fan_in) FC weights.",
        "Hardcodes hidden_size=1536, hidden_size_expanded=6144, out_hidden_size=3584, merge_size=2.",
    ),
    ("L1", "021_vision_cu_seqlens_variable_length_attention"): (
        "Attention (Variable-Length)",
        "varlen_cu_seqlens_metadata",
        ["weight_magnitude_scaling"],
        "Generates valid monotonic cu_seqlens boundary array starting at 0 and ending at total_seq_len of length num_seqs, plus 0.02-scaled QKV/proj weights and zero biases.",
        "cos and sin are generated as plain torch.randn (not trigonometric cos/sin).",
    ),
    ("L1", "023_multimodal_rope_position_computation_with_grid_based_indexing"): (
        "Embedding/Positional (3D MRoPE)",
        "multimodal_grid_geometry",
        ["positional_and_frequency_structure"],
        "Factorizes total_tokens across num_images into valid grid_thw [t, h, w] rows with even h, w divisible by spatial_merge_size=2 and sum(t*h*w) == total_tokens, plus analytical RoPE inv_freq.",
        "Prevents shape mismatch and invalid spatial merge divisibility in 3D MRoPE.",
    ),
    ("L1", "024_vision_rotary_position_embedding_generation_backward"): (
        "Embedding/Positional (Backward)",
        "bounded_index_and_routing",
        [],
        "Generates in-bounds 2D grid indices pos_ids in [0, max_grid_size) for frequency table gather/scatter backward alongside random FP32 gradients and embeddings.",
        "inv_freq and emb are plain randn; only pos_ids requires bounded integer range.",
    ),
    ("L1", "027_video_spatial_attention_with_rope_3d"): (
        "Attention (Video 3D RoPE)",
        "positional_and_frequency_structure",
        ["weight_magnitude_scaling", "scalar_binding"],
        "Generates analytical 3D RoPE temporal_freqs and spatial_freqs (theta=10000), 0.02-scaled QKV/out weights with zero biases, and scalar scale = 1/sqrt(head_dim).",
        "All inputs are FP32.",
    ),
    ("L1", "042_moe_expert_load_balancing_and_token_capacity_backward"): (
        "MoE (Backward)",
        "bounded_index_and_routing",
        ["backward_saved_tensor_consistency"],
        "Generates in-bounds topk_idx in [0, n_routed_experts), derives consistent binary expert_mask via scatter_(1, topk_idx, 1) and tokens_per_expert = expert_mask.sum(0), and fixes training=tensor([True]).",
        "Couples discrete routing indices with count reductions for load-balance loss backward.",
    ),
    ("L1", "044_moe_expert_computation"): (
        "MoE (Expert MLP)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique expert_ids via randperm(num_experts)[:k], positive normalized expert_weights summing to 1, and 0.02-scaled 3D SwiGLU expert weights.",
        "Loop over num_tokens in Python to guarantee unique experts per token.",
    ),
    ("L1", "057_mtp_shifted_embedding_with_dual_rms_norm_fusion"): (
        "Embedding / Normalization (MTP)",
        "bounded_index_and_routing",
        ["norm_weight_init", "weight_magnitude_scaling", "scalar_binding"],
        "Generates in-bounds vocab indices input_ids in [0, vocab_size=157184), near-1 RMSNorm weights (1 + 0.01*N(0,1)), 0.02-scaled eh_proj_weight, and scalar rms_norm_eps=1e-6.",
        "Prevents out-of-bounds embedding lookup on vocab_size=157184.",
    ),
    ("L1", "058_moe_expert_token_radix_sort_with_prefix_sum"): (
        "MoE (Routing Sort / Prefix Sum)",
        "bounded_index_and_routing",
        [],
        "Generates in-bounds int32 expert indices topk_idx in [0, num_experts) required for O(N) counting/radix sort and prefix-sum expert offsets.",
        "One of the 3 integer/boolean-only ('Mixed' precision) problems in the dataset.",
    ),
    ("L1", "062_kv_cache_update_with_rope_backward"): (
        "KV-Cache Update (Backward)",
        "kv_cache_and_position_indexing",
        [],
        "Generates valid sequential int64 cache_position = arange(new_seq_len) within [0, max_seq_len) alongside random BF16 cache gradients, key_states, cos, and sin.",
        "Dense static KV cache backward, NOT paged KV cache.",
    ),
    ("L1", "072_cross_attention_qkv_projection_with_gqa_repeat_backward"): (
        "Attention (Backward)",
        "weight_magnitude_scaling_only",
        [],
        "Applies 1/sqrt(fan_in) and 1/sqrt(q_out_dim) scaling to Q/K/V weights, encoder/decoder hidden states, and upstream gradients for numerical stability; no structural index constraints.",
        "Uses non-standard entrypoint name 'gen_inputs' (second of only 2 tasks in entire dataset).",
    ),
    ("L1", "075_grouped_query_self_attention_with_rope"): (
        "Attention (GQA + RoPE)",
        "positional_and_frequency_structure",
        ["weight_magnitude_scaling", "scalar_binding"],
        "Generates sequential position_ids = arange(seq_len), analytical RoPE inv_freq (theta=10000), 0.02-scaled Q/K/V/O weights, and scalar is_causal=False.",
        "All float tensors are FP32.",
    ),
    ("L1", "087_embedding_with_initial_layernorm_backward"): (
        "Embedding / Normalization (Backward)",
        "bounded_index_and_routing",
        ["numerical_stability_domain"],
        "Generates in-bounds vocab indices input_ids in [0, vocab_size) for embedding scatter-add backward and strictly positive rstd = rsqrt(U(0.1, 2.1) + 1e-6).",
        "Avoids out-of-bounds scatter and negative/zero rstd.",
    ),
    ("L1", "093_grouped_topk_moe_routing_backward"): (
        "MoE (Routing Backward)",
        "backward_saved_tensor_consistency",
        ["bounded_index_and_routing", "probability_simplex", "weight_magnitude_scaling", "scalar_binding"],
        "Generates coupled forward-saved MoE routing tensors: scores = sigmoid(logits), unique per-token topk_indices via randperm, gathered topk_weights, denominator, topk_weights_normalized, 0.02-scaled weight, and routed_scaling_factor=2.5.",
        "Couples scores, indices, gathered weights, and normalization denominator.",
    ),
    ("L1", "094_time_decay_exponential_stabilization"): (
        "SSM / Linear Attention (RWKV)",
        "numerical_stability_domain",
        [],
        "Initializes RWKV recurrence states safely (max_state = -1e38, num_state = 0, den_state = 0) and scales time_decay / time_first by 0.5 to prevent exp() overflow.",
        "Classic numerical-stability domain constraint for log-space recurrence.",
    ),

    # ── L2 (33 active custom tasks; excludes 6 stale-entrypoint L2 tasks) ────
    ("L2", "006_multimodal_rope_position_calculation"): (
        "Embedding/Positional (3D MRoPE)",
        "multimodal_grid_geometry",
        ["bounded_index_and_routing", "attention_mask_structure"],
        "Constructs structurally coupled multimodal input_ids with special vision_start/image/video token markers matching exact total_num_images and total_num_videos across batches, valid even-sized image_grid_thw/video_grid_thw, positive second_per_grid_ts, and all-ones attention_mask.",
        "Third of the 3 'Mixed' precision problems in the dataset (int64/fp32 inputs, int64 outputs).",
    ),
    ("L2", "009_decoder_layer_with_residual_connections"): (
        "Fused Block (Decoder Layer + MoE)",
        "attention_mask_structure",
        ["weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Constructs upper-triangular -inf causal attention_mask, ones Q/K norm weights, 0.02-scaled Q/K/V/O/router/expert weights, 0.01-scaled biases, and scalar rms_norm_eps=1e-6.",
        "cos and sin are plain randn; causal mask prevents NaN in softmax.",
    ),
    ("L2", "010_moe_expert_computation_with_weighted_accumulation"): (
        "MoE (Expert Dispatch & Combine)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique selected_experts via randperm(num_experts)[:k], sum-to-1 FP32 routing_weights, and 0.02-scaled BF16 3D expert MLP weights.",
        "Standard MoE routing + expert weight setup.",
    ),
    ("L2", "011_moe_sparse_routing_and_dispatch_backward"): (
        "MoE (Routing Backward)",
        "backward_saved_tensor_consistency",
        ["bounded_index_and_routing", "probability_simplex", "weight_magnitude_scaling"],
        "Generates consistent forward-saved MoE routing tensors: routing_probs = softmax(router_logits), topk selected_experts and routing_weights_sum, 0.02-scaled gate_weight, and 0.1/0.01-scaled upstream gradients.",
        "Uses torch.topk on softmax probs to couple indices with probabilities.",
    ),
    ("L2", "012_moe_expert_batched_execution_with_capacity_factor"): (
        "MoE (Batched Capacity Dispatch)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique selected_experts via randperm, softmax-normalized routing_weights, and 1/sqrt(fan_in) Xavier-scaled 3D expert weights.",
        "Explicit fan_in-aware Xavier scaling for [E, H, I] and [E, I, H] tensors.",
    ),
    ("L2", "013_expert_weighted_aggregation_with_shared_expert"): (
        "MoE (Routed + Shared Expert)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique selected_experts via randperm, sum-to-1 routing_weights, and 0.02-scaled routed and shared expert MLP weights.",
        "Includes 4 shared-expert weight tensors alongside 3 routed-expert weight tensors.",
    ),
    ("L2", "014_audio_encoder_varlen_attention_with_chunking_backward"): (
        "Attention (Varlen Audio Backward)",
        "varlen_cu_seqlens_metadata",
        [],
        "Generates balanced monotonic int32 cu_seqlens of length num_chunks + 1 starting at 0 and ending at total_seq_len, alongside random BF16 Q/K/V/weights/gradients.",
        "Distributes total_seq_len evenly across num_chunks.",
    ),
    ("L2", "017_fused_vision_cu_seqlens_attention_with_2d_rope_backward"): (
        "Attention (Varlen Vision Backward)",
        "varlen_cu_seqlens_metadata",
        ["weight_magnitude_scaling", "scalar_binding"],
        "Generates balanced monotonic int32 cu_seqlens ending at total_seq_len, 0.02/0.01-scaled QKV/proj weights & biases, and scalars attention_dropout=0.0, scaling=head_dim**-0.5.",
        "cos/sin generated as plain randn.",
    ),
    ("L2", "018_cu_seqlens_variable_length_vision_attention"): (
        "Attention (Varlen Vision)",
        "varlen_cu_seqlens_metadata",
        ["weight_magnitude_scaling"],
        "Generates monotonic positive int64 cu_seqlens (cumsum of balanced lengths, without leading 0, ending at total_seq_len) plus 0.02-scaled QKV/proj weights and zero biases.",
        "Note convention difference: cu_seqlens excludes leading 0 (length == num_sequences).",
    ),
    ("L2", "024_moe_expert_parallel_execution"): (
        "MoE (256-Expert Dispatch)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates in-bounds topk_indices in [0, n_routed_experts), softmax-normalized topk_weights, and 0.02-scaled 3D expert MLP weights.",
        "Uses randint (not randperm), so duplicate expert indices per token are possible.",
    ),
    ("L2", "025_moe_expert_parallel_execution_backward"): (
        "MoE (Backward)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique topk_indices via randperm, softmax-normalized topk_weights, and 0.02-scaled FP32 3D expert weights for backward pass.",
        "Unlike forward twin L2/024, uses randperm for unique indices per token.",
    ),
    ("L2", "026_moe_expert_parallel_execution_with_weighted_aggregation"): (
        "MoE (Expert Parallel Aggregation)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique selected_experts via randperm, sum-to-1 FP32 routing_weights, and 0.02-scaled BF16 3D expert weights.",
        "Standard MoE routing + 0.02 weight scaling.",
    ),
    ("L2", "027_grouped_query_attention_with_yarn_rope_and_qk_norm"): (
        "Attention (GQA + YARN + SWA)",
        "attention_mask_structure",
        ["positional_and_frequency_structure", "weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Constructs sliding-window (4096) causal -inf attention_mask, sequential position_ids, YARN-interpolated inv_freq, ones Q/K norm weights, 0.02-scaled projections, and scalars (rms_norm_eps, attention_factor, scaling).",
        "Combines sliding window causal mask with YARN RoPE frequency formula.",
    ),
    ("L2", "031_flux_timestep_guidance_projection_embedding"): (
        "Embedding/Positional (Diffusion Timestep)",
        "positional_and_frequency_structure",
        ["weight_magnitude_scaling"],
        "Generates diffusion timestep ~ U(0, 1), analytical sinusoidal freqs = exp(-log(10000)*2i/d), 0.02-scaled MLP/text-embedder weights, and zero biases.",
        "Ensures valid [0,1] timestep domain and exact sinusoidal frequency grid.",
    ),
    ("L2", "032_dual_stream_attention_with_conditional_cross_attention"): (
        "Attention (Dual-Stream 3D RoPE)",
        "bounded_index_and_routing",
        ["positional_and_frequency_structure", "weight_magnitude_scaling", "scalar_binding"],
        "Generates in-bounds 3D RoPE lookup indices pos_idx_axis{0,1,2} in [0, axis_dim), exact trigonometric rope_cos/sin_axis{0,1,2} tables, 0.02-scaled weights with zero biases, and forwards is_joint_block from axes_and_scalars.",
        "Smuggles scalar is_joint_block inside workload.axes because Workload._validate_inputs forbids mixing custom and scalar.",
    ),
    ("L2", "034_vision_language_cross_attention_fusion"): (
        "Attention (Multimodal Cross-Attention)",
        "multimodal_grid_geometry",
        ["positional_and_frequency_structure", "weight_magnitude_scaling"],
        "Generates sequential language_position_ids, structured 3D vision_grid_thw coordinates (t=i//196, h=(i%196)//14, w=i%14), and 0.02-scaled Q/K/V/O weights and biases.",
        "Deterministic 14x14 spatial grid indexing per temporal frame.",
    ),
    ("L2", "036_convnextv2_layer_with_nhwc_persistence_backward"): (
        "Conv / Fused Block (Backward)",
        "backward_saved_tensor_consistency",
        ["weight_magnitude_scaling", "norm_weight_init", "binary_mask_and_dropout_coupling", "scalar_binding"],
        "Runs complete forward ConvNeXtV2 pass (7x7 depthwise conv, LN, pwconv1, tanh-GELU, GRN) on Kaiming weights, 0.1-scaled input, and Bernoulli drop_mask to generate 15 mutually consistent saved backward tensors.",
        "Full forward replay inside get_inputs under torch.no_grad().",
    ),
    ("L2", "037_qk_norm_rope_attention_core_backward"): (
        "Attention (Backward)",
        "positional_and_frequency_structure",
        ["weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Generates Kaiming-scaled Q/K/V/O weights, near-zero Gemma (1+w) RMSNorm weights, 1/sqrt(hidden_size)-scaled hidden_states, exact trigonometric RoPE cos/sin, and scalars (scaling, attn_logit_softcapping=50.0, rms_norm_eps).",
        "Docstring says 'by running the forward pass' though code actually generates weights + exact RoPE cos/sin without forward matmuls.",
    ),
    ("L2", "038_audio_relative_position_attention"): (
        "Attention (Audio Relative Pos)",
        "positional_and_frequency_structure",
        ["attention_mask_structure", "weight_magnitude_scaling", "scalar_binding"],
        "Generates boolean padding mask (10% padded), analytical log-spaced inv_timescales for sinusoidal relative pos encoding, zero-init per_dim_scale, 0.02-scaled projections, and scalar attention_logits_soft_cap=50.0.",
        "Ensures non-trivial 10% padding rate rather than 50% default random bool.",
    ),
    ("L2", "039_kv_shared_attention_with_rope"): (
        "Attention (KV-Shared GQA)",
        "attention_mask_structure",
        ["positional_and_frequency_structure", "weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Generates sequential position_ids, upper-triangular -inf causal attention_mask, 0.02-scaled Q/K/V/O weights, ones Q/K norm weights, and scalars (rope_theta=10000, softcap=30, rms_norm_eps=1e-6).",
        "Dense attention (KV sharing outputs key/value states, not paged KV cache).",
    ),
    ("L2", "041_kv_shared_attention_with_dual_rope"): (
        "Attention (KV-Shared Dual RoPE)",
        "attention_mask_structure",
        ["positional_and_frequency_structure", "weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Generates sequential position_ids, causal -inf attention_mask, 1/sqrt(fan_in) Xavier Q/K/V/O weights, ones Q/K norm weights, random shared_key/value_states, and scalars (use_shared_kv=False, softcap=30, etc.).",
        "Note: hardcodes use_shared_kv=False across all workloads.",
    ),
    ("L2", "042_ffn_gelu_projection_fused_backward"): (
        "MLP/Activation (Backward)",
        "backward_saved_tensor_consistency",
        ["weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Runs complete forward FFN -> tanh-GELU -> FC2 -> Residual -> LayerNorm pass on Kaiming weights and 0.1-scaled hidden_states to generate mutually consistent saved backward tensors (fc1_output, gelu_output, residual_output, normalized, var).",
        "Full forward replay under torch.no_grad().",
    ),
    ("L2", "045_audio_encoder_to_language_model_multimodal_fusion"): (
        "Multimodal / Attention (Q-Former)",
        "bounded_index_and_routing",
        ["weight_magnitude_scaling"],
        "Generates per-batch sorted unique scatter positions audio_token_positions via randperm(text_seq_len)[:num_audio_tokens].sort(), plus 0.02-scaled encoder/Q-Former/projector weights and zero biases.",
        "Prevents out-of-bounds or duplicate scatter writes into lm_embeddings.",
    ),
    ("L2", "047_moe_training_token_repeat_and_expert_computation"): (
        "MoE (Training Forward)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique topk_idx via randperm, sum-to-1 FP16 topk_weight, and 0.02-scaled FP16 3D expert weights.",
        "Only FP16 problem in L2.",
    ),
    ("L2", "048_moe_expert_inference_batched_dispatch"): (
        "MoE (256-Expert Inference Dispatch)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates per-token unique topk_idx via randperm, sum-to-1 BF16 topk_weight, and 0.02-scaled BF16 3D expert weights.",
        "Computes topk_weight normalization in FP32 before casting to BF16.",
    ),
    ("L2", "051_seqlen-finetuned-reconstructed_hyena_complete_forward_block"): (
        "SSM / Conv (Hyena Block)",
        "numerical_stability_domain",
        ["weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Generates negative exponential decay rates exp_mod_deltas via linspace(log(0.01)/1.5, log(0.01)/0.3) to keep Hyena filter modulation bounded, plus ones sin_freq/norm weights, 0.02-scaled filter/conv/MLP weights, and scalars.",
        "Positive random exp_mod_deltas would explode exp(delta * t) across 32k sequences.",
    ),
    ("L2", "056_language_model_decoder_prenorm_attention_ffn_residual_backward"): (
        "Fused Block (Decoder Backward)",
        "backward_saved_tensor_consistency",
        ["positional_and_frequency_structure", "attention_mask_structure", "weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Executes entire forward Transformer decoder layer (RMSNorm, QKV, exact RoPE cos/sin, GQA causal attention, O-proj, RMSNorm, SwiGLU) on Kaiming weights to produce 20+ mutually consistent saved backward intermediates.",
        "Most complex forward-replay custom input generator in the dataset (~125 lines).",
    ),
    ("L2", "065_sparse_expert_dispatch_and_combine"): (
        "MoE (Dispatch & Combine)",
        "bounded_index_and_routing",
        ["probability_simplex", "weight_magnitude_scaling"],
        "Generates in-bounds router_indices in [0, num_local_experts), softmax-normalized full routing_weights, and 0.02-scaled FP32 expert weights with zero biases.",
        "Uses randint (not randperm) for router_indices.",
    ),
    ("L2", "068_gelu_approximate_feedforward_backward"): (
        "MLP/Activation (Backward)",
        "backward_saved_tensor_consistency",
        ["weight_magnitude_scaling"],
        "Runs forward Linear1 -> tanh-GELU on 0.02-scaled weights so saved linear1_out, tanh_inner (strictly in [-1, 1]), and gelu_out satisfy exact algebraic relationships.",
        "Prevents invalid |tanh_inner| > 1 values that break GELU backward derivative.",
    ),
    ("L2", "071_edit_consistency_loss_with_perceptual_weighting"): (
        "Other (Perceptual Loss / Conv)",
        "binary_mask_and_dropout_coupling",
        ["weight_magnitude_scaling", "probability_simplex", "scalar_binding"],
        "Generates binary spatial edit_mask in {0, 1}, 0.1-scaled 3-stage conv feature-extractor weights with zero biases, uniform scale_weights = 1/3, and fixed loss-weight scalars.",
        "Combines binary spatial mask with normalized multi-scale loss weights.",
    ),
    ("L2", "072_region_aware_self_attention_with_edit_bias_backward"): (
        "Attention (Backward)",
        "backward_saved_tensor_consistency",
        ["binary_mask_and_dropout_coupling", "attention_mask_structure", "weight_magnitude_scaling", "scalar_binding"],
        "Runs full forward region-aware self-attention (binary edit_region_mask, position/edit biases, all-ones attention_mask, softmax, dropout) to produce 10 consistent saved backward intermediates.",
        "Couples attention_scores, attention_probs, dropout_mask, attention_probs_dropped, and attention_output.",
    ),
    ("L2", "076_sam_hq_vision_attention_with_relative_position_backward"): (
        "Attention (Vision Backward)",
        "weight_magnitude_scaling_only",
        ["scalar_binding"],
        "Applies Kaiming scaling to QKV/proj weights (zero biases), 0.02 scaling to rel_pos_h/rel_pos_w, 0.1 scaling to hidden_states, and sets scalar scale = 1/sqrt(head_dim); no discrete indices or forward replay.",
        "Pure numerical scale control + scalar scale binding.",
    ),
    ("L2", "080_moe_complete_layer_with_shared_expert_backward"): (
        "MoE (Complete Layer Backward)",
        "backward_saved_tensor_consistency",
        ["bounded_index_and_routing", "probability_simplex", "weight_magnitude_scaling"],
        "Runs forward router (F.linear -> sigmoid -> topk -> normalize) and forward shared expert (F.linear -> silu * up) to produce coupled saved tensors (router_logits, scores, topk_indices, topk_weights, score_mask, shared_*).",
        "Combines MoE routing replay and shared-expert MLP replay.",
    ),

    # ── Quant (26 active custom tasks: 12 FP8 + 14 NVFP4) ────────────────────
    ("Quant", "003_fp8_mlp_gate_up_projection"): (
        "Quant / MLP (FP8)",
        "quant_float_then_quantize_fp8",
        ["weight_magnitude_scaling"],
        "Generates FP32 activations & 1/sqrt(H)-scaled gate/up weights, computes BlockWise1x128 (act) and BlockWise128x128 (weight) scales, clamps & casts to float8_e4m3fn, and returns quantized tensors + CuBLAS-transposed FP32 scales.",
        "Full float-then-quantize FP8 W8A8 boundary.",
    ),
    ("Quant", "005_fp8_moe_router_projection"): (
        "Quant / MoE Router (FP8)",
        "quant_float_then_quantize_fp8",
        ["dimension_padding_alignment"],
        "Generates BF16->FP32 activations & gate weights, zero-pads 64 experts to 128 for BlockWise128x128 compatibility, computes scales, clamps & casts to float8_e4m3fn, and returns quantized tensors + transposed FP32 scales.",
        "Full float-then-quantize FP8 W8A8 boundary + 64->128 expert padding.",
    ),
    ("Quant", "006_fp8_vision_attention_output_projection"): (
        "Quant / Attention Proj (FP8)",
        "quant_bf16_plus_precomputed_fp8_scales",
        [],
        "Generates unscaled BF16 attn_output and weight, and precomputes consistent BlockWise1x128 scale_attn and BlockWise128x128 scale_weight in FP32 (actual FP8 casting occurs inside run()).",
        "Hybrid boundary: BF16 payloads paired with precomputed FP8 block scales.",
    ),
    ("Quant", "008_nvfp4_multimodal_embedding_projection"): (
        "Quant / Multimodal Proj (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        ["bounded_index_and_routing", "binary_mask_and_dropout_coupling"],
        "Quantizes FP32 vision_proj_weight via BlockWiseScalerNVFP4.quantize (packed float4_e2m1fn_x2 + float8_e4m3fn 16-elem block scales + FP32 global decode scalar), plus valid vocab text_input_ids and exact-count boolean vision_token_mask via randperm.",
        "Combines NVFP4 weight quantization with multimodal index/mask structural constraints.",
    ),
    ("Quant", "009_nvfp4_vision_temporal_patch_merge_with_projection"): (
        "Quant / Vision Proj (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling"],
        "Quantizes Xavier-scaled (sqrt(2/(N+K))) FP32 weight to packed NVFP4 + E4M3FN block scales + 0-D FP32 global_scale tensor, alongside BF16 x and zero bias.",
        "Note: weight_global_scale returned as 0-D tensor rather than Python float scalar.",
    ),
    ("Quant", "010_fp8_attention_output_projection"): (
        "Quant / Attention Proj (FP8)",
        "quant_minimal_bf16_passthrough",
        [],
        "Returns plain unscaled torch.randn BF16 attn_output and o_proj_weight; neither FP8 codes nor scales cross the boundary (all FP8 quantization happens inside run()).",
        "Functionally redundant with default random input generator (no scaling, no structural constraint).",
    ),
    ("Quant", "011_fp8_moe_gate_routing"): (
        "Quant / MoE Router (FP8)",
        "quant_bf16_plus_precomputed_fp8_scales",
        ["scalar_binding"],
        "Generates BF16 hidden_states, weight, 0.1-scaled e_score_correction_bias, precomputes consistent BlockWise1x128 scale_x and BlockWise128x128 scale_w, and fixes scalar routed_scaling_factor=2.5.",
        "Hybrid boundary: BF16 payloads + precomputed FP8 scales.",
    ),
    ("Quant", "013_fp8_mla_kv_compression_projection"): (
        "Quant / MLA Proj (FP8)",
        "quant_minimal_bf16_passthrough",
        ["norm_weight_init", "dimension_padding_alignment", "scalar_binding"],
        "Generates BF16 hidden_states, padded [640, 7168] kv_a_proj_weight (padded from 576 for FP8 alignment), ones kv_a_layernorm_weight, kv_b_proj_weight, and scalar rms_norm_eps=1e-6; no FP8 tensors/scales at boundary.",
        "All FP8 quantization occurs inside run().",
    ),
    ("Quant", "014_fp8_yarn_rope_embedding"): (
        "Quant / Embedding (FP8 YaRN RoPE)",
        "positional_and_frequency_structure",
        ["scalar_binding"],
        "Generates sequential int64 position_ids = arange(seq_len) and scalars mscale=1.0, mscale_all_dim=1.0; run() performs internal FP8 blockwise quant/dequant on padded frequencies.",
        "No FP8 tensors or scales cross the input boundary.",
    ),
    ("Quant", "015_fp8_mla_attention_output_projection"): (
        "Quant / MLA Proj (FP8)",
        "quant_float_then_quantize_fp8",
        [],
        "Generates BF16->FP32 hidden_states & weight, computes BlockWise1x128 scale_x and BlockWise128x128 scale_w, clamps & casts to float8_e4m3fn, and returns 3D FP8 activations, 2D FP8 weights, and coupled FP32 scales.",
        "Full float-then-quantize FP8 W8A8 boundary.",
    ),
    ("Quant", "017_fp8_shared_expert_mlp"): (
        "Quant / MoE Shared MLP (FP8)",
        "quant_bf16_plus_precomputed_fp8_scales",
        ["weight_magnitude_scaling"],
        "Generates BF16 x and 1/sqrt(fan_in)-scaled gate/up/down weights, and precomputes consistent BlockWise128x128 FP32 weight scales for all three projections.",
        "Hybrid boundary: BF16 weights + precomputed FP8 weight scales (activation scales computed inside run()).",
    ),
    ("Quant", "018_nvfp4_attention_output_projection_with_residual"): (
        "Quant / Attention Proj (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling"],
        "Quantizes 1/sqrt(proj_dim)-scaled FP32 weight via BlockWiseScalerNVFP4.quantize into packed float4_e2m1fn_x2 + E4M3FN block scales + FP32 global_decode scalar, alongside BF16 attn_output and residual.",
        "NVFP4 pre-quantized weight boundary (W4A4 with dynamic activation quantization in run()).",
    ),
    ("Quant", "019_nvfp4_grouped_query_attention"): (
        "Quant / Attention (NVFP4 GQA)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling"],
        "Quantizes four 1/sqrt(fan_in)-scaled Q/K/V/O FP32 weight matrices to NVFP4 (packed FP4 + E4M3FN scales + global decode scalars) alongside BF16 hidden_states, cos, and sin.",
        "Note: cos/sin are plain torch.randn.",
    ),
    ("Quant", "020_nvfp4_linear_layer"): (
        "Quant / Linear (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        [],
        "Quantizes unscaled randn FP32 weight to packed float4_e2m1fn_x2 + E4M3FN 16-element block scales + FP32 global decode scalar, alongside BF16 x.",
        "Canonical NVFP4 linear layer generator.",
    ),
    ("Quant", "021_fp8_mamba2_in_projection"): (
        "Quant / SSM Proj (FP8 Mamba2)",
        "quant_minimal_bf16_passthrough",
        [],
        "Returns plain unscaled torch.randn BF16 hidden_states and weight (padded projection_size=13952); no FP8 codes or scales cross the boundary (all FP8 quantization inside run()).",
        "Functionally redundant with default random input generator.",
    ),
    ("Quant", "022_fp8_mamba2_out_projection"): (
        "Quant / SSM Proj (FP8 Mamba2)",
        "quant_float_then_quantize_fp8",
        [],
        "Generates BF16->FP32 x and w, computes BlockWise1x128 scale_x and BlockWise128x128 scale_w, clamps & casts to float8_e4m3fn, and returns quantized x/w plus CuBLAS-transposed FP32 scales.",
        "Full float-then-quantize FP8 W8A8 boundary.",
    ),
    ("Quant", "023_fp8_mamba2_ssm_discretization"): (
        "Quant / SSM (FP8 Mamba2)",
        "numerical_stability_domain",
        ["scalar_binding"],
        "Generates BF16 activations/weights plus positive dt_bias = ones, analytical A_log = log(arange(1, num_heads+1)), and scalars time_step_limit_min=0.0, time_step_limit_max=inf; no FP8 tensors at boundary.",
        "Only Quant task with fewer than 16 workloads (n_wl=6); FP8 quantization occurs inside run().",
    ),
    ("Quant", "024_nvfp4_attention_output_projection"): (
        "Quant / Attention Proj (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling", "dimension_padding_alignment"],
        "Quantizes 0.02-scaled padded [2816, 4096] FP32 weight to NVFP4 (packed FP4 + E4M3FN block scales + FP32 global decode scalar) alongside FP32 hidden_states.",
        "Inputs activations in FP32.",
    ),
    ("Quant", "025_nvfp4_attention_qkv_projection"): (
        "Quant / Attention Proj (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        [],
        "Quantizes three unscaled randn Q/K/V FP32 weight matrices to NVFP4 (packed FP4 + E4M3FN scales + global decode scalars) alongside FP32 hidden_states.",
        "3 coupled weight-scale-global triples.",
    ),
    ("Quant", "026_nvfp4_mamba2_out_projection"): (
        "Quant / SSM Proj (NVFP4 Mamba2)",
        "quant_float_then_quantize_nvfp4",
        [],
        "Quantizes BOTH FP32 input activations (hidden_states) AND FP32 weights via BlockWiseScalerNVFP4.quantize into packed float4_e2m1fn_x2 + E4M3FN block scales + FP32 global decode scalars.",
        "Unique among NVFP4 tasks: BOTH activations and weights are pre-quantized at the input boundary; note description mentions 2816 padding while code uses 1920.",
    ),
    ("Quant", "027_nvfp4_moe_router_projection"): (
        "Quant / MoE Router (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        [],
        "Quantizes unscaled randn FP32 router weight to NVFP4 (packed FP4 + E4M3FN scales + global scale scalar) alongside FP32 hidden_states and zero-initialized e_score_correction_bias.",
        "Single NVFP4 projection + zero bias correction.",
    ),
    ("Quant", "028_nvfp4_attention_qkv_projection_with_rope"): (
        "Quant / Attention + RoPE (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling", "norm_weight_init", "scalar_binding"],
        "Quantizes three 0.02-scaled Q/K/V FP32 weights to NVFP4 alongside BF16 hidden_states, cos, sin, ones Q/K RMSNorm weights, and scalar rms_norm_eps=1e-6.",
        "Note: cos/sin are plain torch.randn.",
    ),
    ("Quant", "029_nvfp4_fused_mlp_silu_gating"): (
        "Quant / MLP (NVFP4 SwiGLU)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling"],
        "Quantizes three 0.02-scaled gate/up/down FP32 weights to NVFP4 (keeping leading batch dim=1) alongside BF16 x.",
        "3 coupled NVFP4 weight triples.",
    ),
    ("Quant", "030_nvfp4_fused_decoder_layer_pre_norm_attention"): (
        "Quant / Fused Block (NVFP4 Attention)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling", "norm_weight_init", "attention_mask_structure", "scalar_binding"],
        "Quantizes four 1/sqrt(fan_in)-scaled Q/K/V/O FP32 weights to NVFP4 alongside BF16 hidden_states, cos, sin, all-zeros attention_mask, ones norm weights, and scalar rms_norm_eps=1e-6.",
        "Note: attention_mask is all zeros (non-causal) and cos/sin are plain randn.",
    ),
    ("Quant", "032_nvfp4_moe_expert_linear_with_gating"): (
        "Quant / MoE Expert MLP (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling"],
        "Quantizes three 0.02-scaled gate/up/down FP32 weights to NVFP4 alongside BF16 hidden_states.",
        "3 coupled NVFP4 weight triples.",
    ),
    ("Quant", "033_nvfp4_moe_routing_with_topk_selection"): (
        "Quant / MoE Router (NVFP4)",
        "quant_float_then_quantize_nvfp4",
        ["weight_magnitude_scaling"],
        "Quantizes 0.02-scaled FP32 gate weight to NVFP4 (packed FP4 + E4M3FN scales + FP32 global scale scalar) alongside BF16 hidden_states.",
        "Single NVFP4 router weight triple.",
    ),
}

STALE_L2_ANNOTATIONS: dict[str, tuple[str, str, bool]] = {
    "015_audio_sinusoidal_position_embedding_with_conv_projection": (
        "Audio / Conv + PosEmb",
        "Kaiming Conv2d + Xavier linear + sinusoidal PE + embed_scale=sqrt(1024), hardcoded g.manual_seed(42). Workloads use random+scalar instead of custom.",
        True,
    ),
    "033_multi_scale_feature_pyramid": (
        "Vision / Conv U-Net",
        "Kaiming Conv2d/ConvTranspose2d init for 11 conv layers, hardcoded g.manual_seed(42). Workloads use random instead of custom.",
        True,
    ),
    "055_audio_encoder_conv_positional_layer_stack": (
        "Audio / Fused Encoder Stack",
        "Kaiming Conv1d + Xavier QKV/FFN + 0.02 pos emb + ones/zeros LN (no manual_seed). Workloads use random instead of custom.",
        False,
    ),
    "057_residual_coupling_flow_block": (
        "Audio / Normalizing Flow Conv1d",
        "Kaiming Conv1d for 12 conv layers + ones x_mask + reverse=False, hardcoded g.manual_seed(42). Workloads use random+scalar instead of custom.",
        True,
    ),
    "069_joint_transformer_block_residual_path": (
        "Diffusion / Joint Transformer Block",
        "Xavier linear weights + 0.1-scaled temb, hardcoded g.manual_seed(42). Workloads use random instead of custom.",
        True,
    ),
    "078_fused_final_layer_upsample_with_adaptive_norm": (
        "Diffusion / UNet Upsample + AdaGN",
        "Xavier/Kaiming weights + ones/zeros norm + 0.1-scaled timestep_emb + eps=1e-6, hardcoded g.manual_seed(42). Workloads use random+scalar instead of custom.",
        True,
    ),
}

ORPHAN_QUANT_ANNOTATIONS: dict[str, str] = {
    "004_fp8_moe_expert_linear": "Defines dead `def get_inputs` scaling BF16 gate_up/down weights by 1/sqrt(fan_in), but custom_inputs_entrypoint=None and all 16 workloads use 'random' (BF16 inputs, quantized inside run()).",
    "012_fp8_shared_expert_mlp": "Defines dead `def get_inputs` scaling BF16 gate/up/down weights by 1/sqrt(fan_in), but custom_inputs_entrypoint=None and all 16 workloads use 'random' (BF16 inputs, quantized inside run()).",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_precision(inputs: dict, outputs: dict, subset: str, name: str) -> str:
    if (subset, name) in (
        ("L1", "028_hybrid_attention_mask_preparation"),
        ("L1", "058_moe_expert_token_radix_sort_with_prefix_sum"),
        ("L2", "006_multimodal_rope_position_calculation"),
    ):
        return "Mixed"
    in_dtypes = {v["dtype"] for v in inputs.values() if v.get("shape") is not None}
    out_dtypes = {v["dtype"] for v in outputs.values() if v.get("shape") is not None}
    all_dtypes = in_dtypes | out_dtypes
    lname = name.lower()
    if "nvfp4" in lname or "float4_e2m1fn_x2" in all_dtypes or "float4_e2m1" in all_dtypes:
        return "NVFP4"
    if "fp8" in lname or "float8_e4m3fn" in all_dtypes or "float8_e5m2" in all_dtypes:
        return "FP8"
    if "bfloat16" in in_dtypes or "bfloat16" in out_dtypes:
        return "BF16"
    if "float16" in in_dtypes or "float16" in out_dtypes:
        return "FP16"
    if "float32" in in_dtypes or "float32" in out_dtypes:
        return "FP32"
    return "Mixed"


def is_backward(name: str, desc: str) -> bool:
    ln = name.lower()
    ld = (desc or "").lower()
    return (
        "backward" in ln
        or "_bwd" in ln
        or ln.endswith("_grad")
        or "backward pass" in ld
        or "gradients with respect to" in ld
        or "gradient with respect to" in ld
    )


def main() -> None:
    parquet_meta = {}
    subset_summary = {}
    active_custom_tasks = []
    stale_entrypoint_tasks = []
    orphan_get_inputs_tasks = []
    fib_safetensors_tasks = []
    quant_non_custom_tasks = []
    scalar_only_tasks = []

    all_unique_hf_ids = set()
    precision_totals = Counter()
    purpose_counts_total = Counter()
    purpose_counts_by_subset = defaultdict(Counter)

    for sub in SUBSETS:
        p = DATA_DIR / f"{sub}.parquet"
        parquet_meta[sub] = {
            "file": f"data/{sub}.parquet",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        table = pq.read_table(p)
        rows = table.to_pylist()

        sub_hf = set()
        sub_prec = Counter()
        sub_pass = Counter()
        sub_input_combos = Counter()
        sub_wl_total = 0
        sub_ep_cnt = 0
        sub_cwl_cnt = 0
        sub_orphan_cnt = 0
        sub_st_cnt = 0

        for r in rows:
            name = r["name"]
            desc = r.get("description") or ""
            hf_id = r.get("hf_id") or None
            ep = r.get("custom_inputs_entrypoint") or None
            inputs = json.loads(r["inputs"])
            outputs = json.loads(r["outputs"])
            workloads = json.loads(r["workloads"])
            ref = r["reference"]

            sub_wl_total += len(workloads)
            if hf_id:
                sub_hf.add(hf_id)
                all_unique_hf_ids.add(hf_id)

            prec = classify_precision(inputs, outputs, sub, name)
            sub_prec[prec] += 1
            precision_totals[prec] += 1

            pass_type = "backward" if is_backward(name, desc) else "forward"
            sub_pass[pass_type] += 1

            w_types = sorted({v["type"] for w in workloads for v in w["inputs"].values()})
            sub_input_combos["+".join(w_types)] += 1
            has_cwl = "custom" in w_types
            has_st = "safetensors" in w_types

            tree = ast.parse(ref)
            top_funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            has_orphan = (ep is None) and any("input" in fn.lower() for fn in top_funcs if fn != "run")

            if ep is not None:
                sub_ep_cnt += 1
            if has_cwl:
                sub_cwl_cnt += 1
            if has_orphan:
                sub_orphan_cnt += 1
            if has_st:
                sub_st_cnt += 1

            if w_types == ["scalar"]:
                scalar_only_tasks.append({
                    "subset": sub,
                    "name": name,
                    "hf_id": hf_id,
                    "num_workloads": len(workloads),
                    "inputs": {k: v["dtype"] for k, v in inputs.items()},
                    "outputs": {k: v["dtype"] for k, v in outputs.items()},
                })

            if ep is not None and has_cwl:
                key = (sub, name)
                assert key in ACTIVE_CUSTOM_ANNOTATIONS, f"Missing annotation for active custom task {key}"
                op_type, prim_cat, sec_cats, purpose, details = ACTIVE_CUSTOM_ANNOTATIONS[key]
                purpose_counts_total[prim_cat] += 1
                purpose_counts_by_subset[sub][prim_cat] += 1
                active_custom_tasks.append({
                    "subset": sub,
                    "name": name,
                    "hf_id": hf_id,
                    "pass_type": pass_type,
                    "precision": prec,
                    "inferred_op_type": op_type,
                    "op_type_note": "Derived from name/description/reference; op_type column is absent from published Parquet schema.",
                    "custom_inputs_entrypoint": ep,
                    "num_workloads": len(workloads),
                    "workload_input_types": w_types,
                    "num_inputs": len(inputs),
                    "input_dtypes": {k: v["dtype"] for k, v in inputs.items()},
                    "output_dtypes": {k: v["dtype"] for k, v in outputs.items()},
                    "primary_purpose_category": prim_cat,
                    "secondary_purposes": sec_cats,
                    "custom_generator_main_purpose": purpose,
                    "notable_code_details": details,
                })
            elif ep is not None and not has_cwl:
                assert sub == "L2" and name in STALE_L2_ANNOTATIONS, f"Unexpected stale entrypoint {sub}/{name}"
                op_type, note, has_seed = STALE_L2_ANNOTATIONS[name]
                stale_entrypoint_tasks.append({
                    "subset": sub,
                    "name": name,
                    "hf_id": hf_id,
                    "pass_type": pass_type,
                    "precision": prec,
                    "inferred_op_type": op_type,
                    "custom_inputs_entrypoint": ep,
                    "workload_input_types": w_types,
                    "num_workloads": len(workloads),
                    "hardcodes_manual_seed_42": has_seed,
                    "runtime_behavior_in_a9fa0804": "eval_driver.py looks up custom_inputs_entrypoint and passes it to gen_inputs(), which calls get_inputs() every round and discards all returned tensors because workload inputs are typed 'random'/'scalar'.",
                    "analysis": note,
                })
            elif has_orphan:
                assert sub == "Quant" and name in ORPHAN_QUANT_ANNOTATIONS, f"Unexpected orphan def {sub}/{name}"
                orphan_get_inputs_tasks.append({
                    "subset": sub,
                    "name": name,
                    "hf_id": hf_id,
                    "pass_type": pass_type,
                    "precision": prec,
                    "custom_inputs_entrypoint": None,
                    "defined_functions": top_funcs,
                    "workload_input_types": w_types,
                    "num_workloads": len(workloads),
                    "analysis": ORPHAN_QUANT_ANNOTATIONS[name],
                })

            if sub == "FlashInfer-Bench" and has_st:
                w0_types = {k: v["type"] for k, v in workloads[0]["inputs"].items()}
                st_inputs = sorted(k for k, t in w0_types.items() if t == "safetensors")
                rand_inputs = sorted(k for k, t in w0_types.items() if t == "random")
                scal_inputs = sorted(k for k, t in w0_types.items() if t == "scalar")
                sample_path = next(v["path"] for v in workloads[0]["inputs"].values() if v["type"] == "safetensors")
                fib_safetensors_tasks.append({
                    "subset": sub,
                    "name": name,
                    "hf_id": hf_id,
                    "precision": prec,
                    "num_workloads": len(workloads),
                    "safetensors_inputs": st_inputs,
                    "random_inputs": rand_inputs,
                    "scalar_inputs": scal_inputs,
                    "sample_blob_path": sample_path,
                    "is_paged_kv_cache": "paged" in name.lower(),
                })

            if sub == "Quant" and not has_cwl:
                quant_non_custom_tasks.append({
                    "subset": sub,
                    "name": name,
                    "hf_id": hf_id,
                    "precision": prec,
                    "num_workloads": len(workloads),
                    "workload_input_types": w_types,
                    "has_orphan_get_inputs_def": has_orphan,
                    "input_dtypes": {k: v["dtype"] for k, v in inputs.items()},
                })

        subset_summary[sub] = {
            "num_tasks": len(rows),
            "num_workloads": sub_wl_total,
            "active_custom_tasks": sub_cwl_cnt,
            "entrypoint_set_tasks": sub_ep_cnt,
            "stale_entrypoint_unused_tasks": sub_ep_cnt - sub_cwl_cnt,
            "orphan_get_inputs_def_tasks": sub_orphan_cnt,
            "ast_get_or_gen_inputs_tasks": sub_ep_cnt + sub_orphan_cnt,
            "safetensors_tasks": sub_st_cnt,
            "task_input_type_combos": dict(sub_input_combos),
            "forward_tasks": sub_pass["forward"],
            "backward_tasks": sub_pass["backward"],
            "precision_counts": dict(sub_prec),
            "unique_hf_ids": len(sub_hf),
        }

    # Verify 100% coverage of our annotation dicts
    assert len(active_custom_tasks) == len(ACTIVE_CUSTOM_ANNOTATIONS) == 81
    assert len(stale_entrypoint_tasks) == 6
    assert len(orphan_get_inputs_tasks) == 2
    assert len(fib_safetensors_tasks) == 9
    assert len(quant_non_custom_tasks) == 7

    inventory = {
        "metadata": {
            "audit_scope": "Direction 1: SOL-ExecBench fixed-version dataset inventory, paper vs pinned dataset reconciliation, and complete custom-input task catalog",
            "pinned_repo": {
                "url": "https://github.com/NVIDIA/SOL-ExecBench",
                "commit": "a9fa0804c793d438e70850c33fe34426e66d53dd",
                "commit_date": "2026-07-15T10:31:28-07:00",
                "commit_title": "Add v1.1 timing methodology (#18)",
            },
            "pinned_dataset": {
                "url": "https://huggingface.co/datasets/nvidia/SOL-ExecBench",
                "revision": "63699402f003496acc3af4eb534a5304a8ac1ea9",
                "revision_date": "2026-04-15T17:46:25Z",
                "revision_title": "Remove bad workloads and update slow references",
                "earlier_paper_era_revision": {
                    "revision": "7b9ba992844ebecf6d2807e6e6c728bcc09bc638",
                    "revision_date": "2026-03-18T19:56:16Z",
                    "revision_title": "benchmark dump",
                    "diff_to_63699402": "Zero tasks added/removed; zero custom_inputs_entrypoint or custom workload count changes. Only 3 tasks changed: L1/018 reference & UUIDs updated (13 workloads), L1/053 workloads 16->12 (-4), L2/029 workloads 16->9 (-7). Quant and FlashInfer-Bench parquets are byte-identical.",
                },
                "parquet_files_verified_against_hf_api": parquet_meta,
                "parquet_columns": ["name", "description", "hf_id", "axes", "inputs", "outputs", "reference", "custom_inputs_entrypoint", "workloads"],
                "schema_notes": [
                    "op_type is absent from published Parquet files (not in scripts/convert_to_parquet.py EXPORTED_FIELDS).",
                    "constraints is absent from Definition Pydantic model in commit a9fa0804 despite being documented in docs/definition.md.",
                    "L2.parquet uses tolerance key 'required_match_ratio' across all 1,299 workloads, whereas Quant.parquet (518) and ToleranceSpec in a9fa0804 use 'required_matched_ratio' (causing L2's per-workload ratio to be silently ignored by Pydantic).",
                    "External FlashInfer-Trace .safetensors blobs referenced by 9 FlashInfer-Bench tasks are not bundled inside the HF nvidia/SOL-ExecBench repo.",
                ],
            },
            "paper_reference": {
                "arxiv_id": "2603.19173v1",
                "date": "2026-03-19",
                "title": "SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits",
            },
        },
        "summary_counts": {
            "total_tasks": sum(v["num_tasks"] for v in subset_summary.values()),
            "total_workloads": sum(v["num_workloads"] for v in subset_summary.values()),
            "active_custom_tasks": len(active_custom_tasks),
            "entrypoint_set_tasks": sum(v["entrypoint_set_tasks"] for v in subset_summary.values()),
            "stale_entrypoint_unused_tasks": len(stale_entrypoint_tasks),
            "orphan_get_inputs_def_tasks": len(orphan_get_inputs_tasks),
            "ast_get_or_gen_inputs_tasks": sum(v["ast_get_or_gen_inputs_tasks"] for v in subset_summary.values()),
            "safetensors_tasks": len(fib_safetensors_tasks),
            "scalar_only_tasks": len(scalar_only_tasks),
            "forward_tasks": sum(v["forward_tasks"] for v in subset_summary.values()),
            "backward_tasks": sum(v["backward_tasks"] for v in subset_summary.values()),
            "precision_totals": dict(precision_totals),
            "unique_hf_ids_total": len(all_unique_hf_ids),
            "by_subset": subset_summary,
            "active_custom_primary_purpose_counts": dict(purpose_counts_total.most_common()),
            "active_custom_primary_purpose_by_subset": {
                sub: dict(purpose_counts_by_subset[sub].most_common()) for sub in ["L1", "L2", "Quant"]
            },
        },
        "paper_vs_pinned_reconciliation": [
            {
                "metric": "Total benchmark problems",
                "paper_value": "235 (L1=94, L2=82, Quant=33, FIB=26)",
                "paper_citation": "Section 4, Table 2 (p. 6); Fig 1 (p. 5)",
                "rev_7b9ba992": "235 (94 / 82 / 33 / 26)",
                "rev_63699402": "235 (94 / 82 / 33 / 26)",
                "status": "EXACT_MATCH",
            },
            {
                "metric": "Problems using custom input generation",
                "paper_value": "78 (33%)",
                "paper_citation": "Section 4.1 (p. 7)",
                "rev_7b9ba992": "81 active type=='custom' (34.5%); 87 custom_inputs_entrypoint set (37.0%); 89 AST get_inputs/gen_inputs defs (37.9%)",
                "rev_63699402": "81 active type=='custom' (34.5%: L1=22, L2=33, Quant=26, FIB=0); 87 entrypoint set (37.0%: +6 stale L2); 89 AST defs (+2 orphan Quant)",
                "status": "MISMATCH (+3 active / +9 entrypoint / +11 AST defs vs paper 78)",
            },
            {
                "metric": "Paged KV caches via custom input generation",
                "paper_value": "Cited as example of the 78 custom-input problems ('structured inputs such as paged KV caches, MoE routing tensors, and sparse attention masks')",
                "paper_citation": "Section 4.1 (p. 7)",
                "rev_7b9ba992": "0 custom-input tasks use paged KV cache; all 6 paged KV cache tasks are in FlashInfer-Bench using external 'safetensors'",
                "rev_63699402": "0 custom-input tasks use paged KV cache (L1/018 & L1/062 are dense static KV caches); all 6 paged KV cache tasks are in FIB using 'safetensors'",
                "status": "MISMATCH_IN_MECHANISM (safetensors traces, not Python custom_inputs_entrypoint)",
            },
            {
                "metric": "Total workloads across categories",
                "paper_value": "3,955 evaluated (L1=1,479, L2=1,298, Quant=518, FIB=660); prose says 'each problem has 16 workloads (FIB: 7-48)'",
                "paper_citation": "Section 4.1 (p. 7) & Section 5.4 Fig 10(a) (p. 16)",
                "rev_7b9ba992": "3,968 (L1=1,484, L2=1,306, Quant=518, FIB=660)",
                "rev_63699402": "3,957 (L1=1,480, L2=1,299, Quant=518, FIB=660); 18 non-FIB tasks have != 16 workloads (range 4-20)",
                "status": "MINOR_DRIFT (Quant & FIB exact; L1 +1 and L2 +1 vs Fig 10(a), -4 and -7 vs 7b9ba992)",
            },
            {
                "metric": "Forward vs Backward split",
                "paper_value": "189 forward (80%), 46 backward (20%); Quant & FIB 100% forward",
                "paper_citation": "Section 4.1 & Fig 2(a) (p. 6)",
                "rev_7b9ba992": "189 forward, 46 backward (L1: 69/25, L2: 61/21, Quant: 33/0, FIB: 26/0)",
                "rev_63699402": "189 forward, 46 backward (L1: 69/25, L2: 61/21, Quant: 33/0, FIB: 26/0)",
                "status": "EXACT_MATCH",
            },
            {
                "metric": "Primary compute precision breakdown",
                "paper_value": "BF16=107, FP32=79, FP8=19, NVFP4=15, FP16=12, Mixed=3; prose claims 'FP8 (19) and NVFP4 (15) are exclusively in the Quant category' while Table 2 lists Quant=18 FP8 + 15 NVFP4 and FIB=BF16/FP8",
                "paper_citation": "Section 4 Table 2 (p. 6) & Section 4.1 Fig 2(d) (p. 7)",
                "rev_7b9ba992": "BF16=107, FP32=79, FP8=19 (18 Quant + 1 FIB), NVFP4=15, FP16=12, Mixed=3",
                "rev_63699402": "BF16=107, FP32=79, FP8=19 (18 Quant + 1 FIB: FIB/020), NVFP4=15 (15 Quant), FP16=12, Mixed=3 (L1/028, L1/058, L2/006)",
                "status": "COUNTS_EXACT_MATCH_BUT_PROSE_CONTRADICTION (1 FP8 task is in FIB, not exclusively Quant)",
            },
            {
                "metric": "Source model count",
                "paper_value": "124 models processed during subgraph extraction (yielding 7,400 raw subgraphs -> curated to 235 problems)",
                "paper_citation": "Abstract (p. 1); Section 3.1 (p. 5); Fig 1 (p. 5)",
                "rev_7b9ba992": "96 unique hf_id across 209 L1/L2/Quant tasks; all 26 FIB tasks have empty/null hf_id",
                "rev_63699402": "96 unique hf_id across 209 L1/L2/Quant tasks (L1=66, L2=56, Quant=11); all 26 FIB tasks have empty/null hf_id (paper Table 2 attributes FIB to 3 families: Llama-3.1-8B, Qwen3-30B-A3B, DeepSeek-V3/R1)",
                "status": "SCOPE_DIFFERENCE (124 processed pre-curation vs 96 unique hf_id surviving in L1/L2/Quant)",
            },
        ],
        "active_custom_tasks": active_custom_tasks,
        "edge_case_and_adjacent_tasks": {
            "stale_entrypoint_unused_in_workloads": stale_entrypoint_tasks,
            "orphan_get_inputs_def_without_entrypoint": orphan_get_inputs_tasks,
            "flashinfer_bench_safetensors_tasks": fib_safetensors_tasks,
            "quant_non_custom_tasks": quant_non_custom_tasks,
            "scalar_only_tasks": scalar_only_tasks,
        },
    }

    out_json = OUT_DIR / "sol_custom_tasks_inventory.json"
    out_json.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_json} ({out_json.stat().st_size} bytes)")
    print("Active custom primary purpose counts:", inventory["summary_counts"]["active_custom_primary_purpose_counts"])
    print("By subset:", json.dumps(inventory["summary_counts"]["active_custom_primary_purpose_by_subset"], indent=2))


if __name__ == "__main__":
    main()
