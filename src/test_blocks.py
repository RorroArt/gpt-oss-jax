from model import rms_norm
from ref import RMSNorm

import numpy as np
import jax.numpy as jnp
import torch


def test_rms_norm():
    """Test RMS normalization with various random inputs."""
    np.random.seed(42)
    
    test_cases = [
        (32, "small_sequence"),
        (128, "medium_sequence"), 
        (256, "large_sequence"),
        (512, "max_sequence"),
        (1, "single_token")
    ]
    
    for sequence_length, case_name in test_cases:
        x_LD = np.random.uniform(-10.0, 10.0, (sequence_length, 2880)).astype(np.float32)
        scale_data = np.random.uniform(0.1, 2.0, (2880,)).astype(np.float32)
        
        x_jax = jnp.array(x_LD)
        scale_jax = jnp.array(scale_data)
        x_torch = torch.from_numpy(x_LD)
        scale_torch = torch.from_numpy(scale_data)
        
        jax_result = rms_norm(scale_jax, x_jax)
        torch_ref = RMSNorm(2880)
        torch_ref.scale.data = scale_torch
        torch_result = torch_ref(x_torch)

        jax_result_np = np.array(jax_result)
        torch_result_np = torch_result.detach().numpy()
        
        assert jax_result_np.shape == torch_result_np.shape == (sequence_length, 2880)

        np.testing.assert_allclose(
            jax_result_np, torch_result_np, rtol=1e-5, atol=1e-6,
            err_msg=f"RMS norm results don't match for {case_name} (len={sequence_length})"
        )

        output_var = np.var(jax_result_np, axis=-1)
        np.testing.assert_allclose(
            output_var, 1.0, rtol=0.1,
            err_msg=f"Output variance should be ~1.0 for {case_name}"
        )
        
        if np.max(np.abs(x_LD)) < 1.0:
            double_scale = scale_jax * 2.0
            double_result = rms_norm(double_scale, x_jax)
            double_result_np = np.array(double_result)
            scale_ratio = np.mean(np.abs(double_result_np)) / np.mean(np.abs(jax_result_np))
            assert 1.5 < scale_ratio < 2.5, f"Scale ratio should be ~2.0 for {case_name}, got {scale_ratio}"


def test_rope():
    """Test RoPE with fixed 64 attention heads and 64 head dimension."""
    from model import rope, ModelConfig
    from ref import RotaryEmbedding
    
    np.random.seed(123)
    
    test_cases = [
        (16, "short_sequence"),
        (64, "medium_sequence"),
        (256, "long_sequence"),
        (512, "max_sequence")
    ]
    
    for sequence_length, case_name in test_cases:
        query_LD = np.random.uniform(-2.0, 2.0, (sequence_length, 8, 8, 64)).astype(np.float32)
        key_LD = np.random.uniform(-2.0, 2.0, (sequence_length, 8, 64)).astype(np.float32)
        
        config = ModelConfig(
            num_attention_heads=64, num_key_value_heads=8, head_dim=64,
            rope_theta=150000.0, initial_context_length=4096,
            rope_scaling_factor=32.0, rope_ntk_alpha=1.0, rope_ntk_beta=32.0,
        )
        
        query_jax = jnp.array(query_LD)
        key_jax = jnp.array(key_LD)
        query_rotated_jax, key_rotated_jax = rope(query_jax, key_jax, config)
        
        torch_rope = RotaryEmbedding(
            head_dim=64, base=int(config.rope_theta), dtype=torch.float32,
            initial_context_length=config.initial_context_length,
            scaling_factor=config.rope_scaling_factor,
            ntk_alpha=config.rope_ntk_alpha, ntk_beta=config.rope_ntk_beta, device=None
        )
        
        query_torch = torch.from_numpy(query_LD)
        key_torch = torch.from_numpy(key_LD)
        query_rotated_torch, key_rotated_torch = torch_rope(query_torch, key_torch)
        
        query_rotated_jax_np = np.array(query_rotated_jax)
        key_rotated_jax_np = np.array(key_rotated_jax)
        query_rotated_torch_np = query_rotated_torch.detach().numpy()
        key_rotated_torch_np = key_rotated_torch.detach().numpy()
        
        assert query_rotated_jax_np.shape == (sequence_length, 8, 8, 64)
        assert key_rotated_jax_np.shape == (sequence_length, 8, 64)
        assert query_rotated_torch_np.shape == (sequence_length, 8, 8, 64)
        assert key_rotated_torch_np.shape == (sequence_length, 8, 64)
        
        np.testing.assert_allclose(
            query_rotated_jax_np, query_rotated_torch_np, rtol=1e-5, atol=1e-6,
            err_msg=f"Query RoPE results don't match for {case_name}"
        )
        
        np.testing.assert_allclose(
            key_rotated_jax_np, key_rotated_torch_np, rtol=1e-5, atol=1e-6,
            err_msg=f"Key RoPE results don't match for {case_name}"
        )


def test_sdpa():
    """Test Scaled Dot Product Attention."""
    from model import sdpa
    from ref import sdpa as ref_sdpa
    
    np.random.seed(456)
    
    test_cases = [
        (32, "short_sdpa"),
        (64, "medium_sdpa"),
        (128, "long_sdpa"),
        (256, "max_sdpa")
    ]
    
    for sequence_length, case_name in test_cases:
        Q_HMD = np.random.uniform(-2.0, 2.0, (sequence_length, 8, 8, 64)).astype(np.float32)
        K_KMD = np.random.uniform(-2.0, 2.0, (sequence_length, 8, 1, 64)).astype(np.float32)
        V_KMD = np.random.uniform(-2.0, 2.0, (sequence_length, 8, 1, 64)).astype(np.float32)
        S_HM = np.random.uniform(-1.0, 1.0, (8, 8)).astype(np.float32)
        sm_scale = 1.0 / np.sqrt(64)
        
        jax_result = sdpa(
            jnp.array(Q_HMD), jnp.array(K_KMD), jnp.array(V_KMD), 
            jnp.array(S_HM), sm_scale, sliding_window=128
        )
        
        torch_result = ref_sdpa(
            torch.from_numpy(Q_HMD), torch.from_numpy(K_KMD.squeeze(2)), 
            torch.from_numpy(V_KMD.squeeze(2)), torch.from_numpy(S_HM), 
            sm_scale, sliding_window=128
        )
        
        jax_result_np = np.array(jax_result)
        torch_result_np = torch_result.detach().numpy()
        
        assert jax_result_np.shape == torch_result_np.shape == (sequence_length, 8 * 8 * 64)
        np.testing.assert_allclose(jax_result_np, torch_result_np, rtol=1e-4, atol=1e-5)


def test_attention():
    """Test attention block."""
    from model import attention_block, rope
    from ref import AttentionBlock
    
    np.random.seed(789)
    
    test_cases = [(16, "short_attn"), (64, "medium_attn"), (128, "long_attn")]
    
    for sequence_length, case_name in test_cases:
        x_QD = np.random.uniform(-2.0, 2.0, (sequence_length, 2880)).astype(np.float32)
        
        norm_weight_D = np.ones(2880, dtype=np.float32)
        qkv_size = 64 * (64 + 2 * 8)
        qkv_weight = np.random.randn(qkv_size, 2880).astype(np.float32) * 0.02
        out_weight = np.random.randn(2880, 64 * 64).astype(np.float32) * 0.02
        sinks = np.random.randn(64, 8).astype(np.float32)
        
        jax_result = attention_block(
            jnp.array(norm_weight_D), jnp.array(qkv_weight), jnp.array(out_weight),
            jnp.array(sinks), jnp.array(x_QD), layer_idx=0, 
            num_attention_heads=64, num_key_value_heads=8, head_dim=64,
            sliding_window=128, rope=rope
        )
        
        from ref import ModelConfig as RefModelConfig
        torch_attn = AttentionBlock(
            RefModelConfig(
                vocab_size=201088, hidden_size=2880, num_layers=24,
                num_attention_heads=64, num_key_value_heads=8, head_dim=64,
                intermediate_size=2880, num_experts=32, experts_per_token=4,
                sliding_window=128, swiglu_limit=7.0
            ), layer_idx=0
        )
        torch_attn.norm.scale.data = torch.from_numpy(norm_weight_D)
        torch_attn.qkv.weight.data = torch.from_numpy(qkv_weight)
        torch_attn.out.weight.data = torch.from_numpy(out_weight)
        torch_attn.sinks.data = torch.from_numpy(sinks)
        
        torch_result = torch_attn(torch.from_numpy(x_QD))
        
        np.testing.assert_allclose(
            np.array(jax_result), torch_result.detach().numpy(), 
            rtol=1e-4, atol=1e-5
        )


def test_swiglu():
    """Test SwiGLU activation."""
    from model import swiglu
    from ref import swiglu as ref_swiglu
    
    np.random.seed(101)
    
    test_shapes = [(32, 128), (64, 256), (128, 512), (16, 1024)]
    
    for shape in test_shapes:
        x_data = np.random.uniform(-5.0, 5.0, shape).astype(np.float32)
        
        jax_result = swiglu(jnp.array(x_data), alpha=1.702, limit=7.0)
        torch_result = ref_swiglu(torch.from_numpy(x_data), alpha=1.702, limit=7.0)
        
        np.testing.assert_allclose(
            np.array(jax_result), torch_result.detach().numpy(),
            rtol=1e-5, atol=1e-6
        )


def test_mlp_block():
    """Test MLP block."""
    from model import mlp_block
    from ref import MLPBlock
    
    np.random.seed(202)
    
    test_cases = [(32, "short_mlp"), (64, "medium_mlp"), (128, "long_mlp")]
    
    for sequence_length, case_name in test_cases:
        x_QD = np.random.uniform(-2.0, 2.0, (sequence_length, 2880)).astype(np.float32)
        
        norm_weight = np.ones(2880, dtype=np.float32)
        gate_weight = np.random.randn(32, 2880).astype(np.float32) * 0.02
        mlp1_weight = np.random.randn(32, 2880 * 2, 2880).astype(np.float32) * 0.02
        mlp1_bias = np.random.randn(32, 2880 * 2).astype(np.float32) * 0.02
        mlp2_weight = np.random.randn(32, 2880, 2880).astype(np.float32) * 0.02
        mlp2_bias = np.random.randn(32, 2880).astype(np.float32) * 0.02
        
        jax_result = mlp_block(
            jnp.array(norm_weight), jnp.array(gate_weight), jnp.array(mlp1_weight),
            jnp.array(mlp1_bias), jnp.array(mlp2_weight), jnp.array(mlp2_bias),
            jnp.array(x_QD), experts_per_token=4, swiglu_limit=7.0
        )
        
        from ref import ModelConfig as RefModelConfig
        torch_mlp = MLPBlock(
            RefModelConfig(
                vocab_size=201088, hidden_size=2880, num_layers=24,
                num_attention_heads=64, num_key_value_heads=8, head_dim=64,
                intermediate_size=2880, num_experts=32, experts_per_token=4,
                sliding_window=128, swiglu_limit=7.0
            )
        )
        torch_mlp.norm.scale.data = torch.from_numpy(norm_weight)
        torch_mlp.gate.weight.data = torch.from_numpy(gate_weight)
        torch_mlp.mlp1_weight.data = torch.from_numpy(mlp1_weight)
        torch_mlp.mlp1_bias.data = torch.from_numpy(mlp1_bias)
        torch_mlp.mlp2_weight.data = torch.from_numpy(mlp2_weight)
        torch_mlp.mlp2_bias.data = torch.from_numpy(mlp2_bias)
        
        torch_result = torch_mlp(torch.from_numpy(x_QD))
        
        np.testing.assert_allclose(
            np.array(jax_result), torch_result.detach().numpy(),
            rtol=1e-3, atol=1e-4
        )


def test_transformer_block():
    """Test full transformer block."""
    from model import transformer_block, ModelConfig
    from ref import TransformerBlock
    
    np.random.seed(303)
    
    test_cases = [(16, "short_transformer"), (32, "medium_transformer"), (64, "long_transformer")]
    
    for sequence_length, case_name in test_cases:
        x_QD = np.random.uniform(-1.0, 1.0, (sequence_length, 2880)).astype(np.float32)
        
        attn_norm_scale = np.ones(2880, dtype=np.float32)
        qkv_size = 64 * (64 + 2 * 8)
        qkv_weight = np.random.randn(qkv_size, 2880).astype(np.float32) * 0.01
        out_weight = np.random.randn(2880, 64 * 64).astype(np.float32) * 0.01
        sinks = np.random.randn(64, 8).astype(np.float32) * 0.1
        
        mlp_norm_scale = np.ones(2880, dtype=np.float32)
        gate_weight = np.random.randn(32, 2880).astype(np.float32) * 0.01
        mlp1_weight = np.random.randn(32, 2880 * 2, 2880).astype(np.float32) * 0.01
        mlp1_bias = np.random.randn(32, 2880 * 2).astype(np.float32) * 0.01
        mlp2_weight = np.random.randn(32, 2880, 2880).astype(np.float32) * 0.01
        mlp2_bias = np.random.randn(32, 2880).astype(np.float32) * 0.01
        
        jax_config = ModelConfig(
            num_attention_heads=64, num_key_value_heads=8, head_dim=64,
            rope_theta=150000.0, initial_context_length=4096,
            rope_scaling_factor=32.0, rope_ntk_alpha=1.0, rope_ntk_beta=32.0,
        )
        
        jax_result = transformer_block(
            jnp.array(attn_norm_scale), jnp.array(qkv_weight), jnp.array(out_weight),
            jnp.array(sinks), jnp.array(mlp_norm_scale), jnp.array(gate_weight),
            jnp.array(mlp1_weight), jnp.array(mlp1_bias), jnp.array(mlp2_weight),
            jnp.array(mlp2_bias), jnp.array(x_QD), layer_idx=0,
            num_attention_heads=64, num_key_value_heads=8, head_dim=64,
            sliding_window=128, experts_per_token=4, swiglu_limit=7.0, config=jax_config
        )
        
        from ref import ModelConfig as RefModelConfig
        torch_config = RefModelConfig(
            vocab_size=201088, hidden_size=2880, num_layers=24,
            num_attention_heads=64, num_key_value_heads=8, head_dim=64,
            intermediate_size=2880, num_experts=32, experts_per_token=4,
            sliding_window=128, swiglu_limit=7.0
        )
        torch_block = TransformerBlock(torch_config, layer_idx=0)
        torch_block.attn.norm.scale.data = torch.from_numpy(attn_norm_scale)
        torch_block.attn.qkv.weight.data = torch.from_numpy(qkv_weight)
        torch_block.attn.out.weight.data = torch.from_numpy(out_weight)
        torch_block.attn.sinks.data = torch.from_numpy(sinks)
        torch_block.mlp.norm.scale.data = torch.from_numpy(mlp_norm_scale)
        torch_block.mlp.gate.weight.data = torch.from_numpy(gate_weight)
        torch_block.mlp.mlp1_weight.data = torch.from_numpy(mlp1_weight)
        torch_block.mlp.mlp1_bias.data = torch.from_numpy(mlp1_bias)
        torch_block.mlp.mlp2_weight.data = torch.from_numpy(mlp2_weight)
        torch_block.mlp.mlp2_bias.data = torch.from_numpy(mlp2_bias)
        
        torch_result = torch_block(torch.from_numpy(x_QD))
        
        np.testing.assert_allclose(
            np.array(jax_result), torch_result.detach().numpy(),
            rtol=1e-2, atol=1e-3
        )



