import jax
import jax.numpy as jnp
from einops import rearrange

from dataclasses import dataclass


@dataclass
class ModelConfig:
    num_hidden_layers: int = 36
    num_experts: int = 128
    experts_per_token: int = 4
    vocab_size: int = 201088
    hidden_size: int = 2880
    intermediate_size: int = 2880
    swiglu_limit: float = 7.0
    head_dim: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    sliding_window: int = 128
    initial_context_length: int = 4096
    rope_theta: float = 150000.0
    rope_scaling_factor: float = 32.0
    rope_ntk_alpha: float = 1.0
    rope_ntk_beta: float = 32.0


@dataclass
class ModelParams:
    embedding_weight: jax.Array  # [vocab_size, hidden_size]
    
    # All layer weights have leading dimension for layer index [num_hidden_layers, ...]
    attn_norm_scale: jax.Array  # [num_hidden_layers, hidden_size]
    qkv_weight: jax.Array  # [num_hidden_layers, qkv_size, hidden_size]
    out_weight: jax.Array  # [num_hidden_layers, hidden_size, num_attention_heads * head_dim]
    sinks: jax.Array  # [num_hidden_layers, num_attention_heads]
    
    mlp_norm_scale: jax.Array  # [num_hidden_layers, hidden_size]
    gate_weight: jax.Array  # [num_hidden_layers, num_experts, hidden_size]
    mlp1_weight: jax.Array  # [num_hidden_layers, num_experts, intermediate_size * 2, hidden_size]
    mlp1_bias: jax.Array  # [num_hidden_layers, num_experts, intermediate_size * 2]
    mlp2_weight: jax.Array  # [num_hidden_layers, num_experts, hidden_size, intermediate_size]
    mlp2_bias: jax.Array  # [num_hidden_layers, num_experts, hidden_size]
    
    norm_scale: jax.Array  # [hidden_size]
    unembedding_weight: jax.Array  # [vocab_size, hidden_size]


def _apply_rotary_emb(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    cos = jnp.expand_dims(cos, -2).astype(x.dtype)
    sin = jnp.expand_dims(sin, -2).astype(x.dtype)
    x1, x2 = jnp.split(x, 2, axis=-1)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return jnp.concatenate([o1, o2], axis=-1)


def _compute_concentration_and_inv_freq(
    head_dim: int,
    base: float,
    initial_context_length: int,
    scaling_factor: float,
    ntk_alpha: float,
    ntk_beta: float,
) -> tuple[float, jax.Array]:
    freq = base ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
    
    if scaling_factor > 1.0:
        import math
        concentration = 0.1 * math.log(scaling_factor) + 1.0
        
        d_half = head_dim / 2
        low = d_half * math.log(initial_context_length / (ntk_beta * 2 * math.pi)) / math.log(base)
        high = d_half * math.log(initial_context_length / (ntk_alpha * 2 * math.pi)) / math.log(base)
        
        interpolation = 1.0 / (scaling_factor * freq)
        extrapolation = 1.0 / freq
        
        ramp = (jnp.arange(d_half, dtype=jnp.float32) - low) / (high - low)
        mask = 1 - jnp.clip(ramp, 0, 1)
        
        inv_freq = interpolation * (1 - mask) + extrapolation * mask
    else:
        concentration = 1.0
        inv_freq = 1.0 / freq
    
    return concentration, inv_freq


def _compute_cos_sin(num_tokens: int, config: ModelConfig) -> tuple[jax.Array, jax.Array]:
    concentration, inv_freq = _compute_concentration_and_inv_freq(
        config.head_dim,
        config.rope_theta,
        config.initial_context_length,
        config.rope_scaling_factor,
        config.rope_ntk_alpha,
        config.rope_ntk_beta,
    )
    t = jnp.arange(num_tokens, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)
    cos = jnp.cos(freqs) * concentration
    sin = jnp.sin(freqs) * concentration
    return cos, sin


def rope(query: jax.Array, key: jax.Array, config: ModelConfig) -> tuple[jax.Array, jax.Array]:
    num_tokens = query.shape[0]
    cos, sin = _compute_cos_sin(num_tokens, config)
    
    query_shape = query.shape
    query = query.reshape(num_tokens, -1, config.head_dim)
    query = _apply_rotary_emb(query, cos, sin)
    query = query.reshape(query_shape)
    
    key_shape = key.shape
    key = key.reshape(num_tokens, -1, config.head_dim)
    key = _apply_rotary_emb(key, cos, sin)
    key = key.reshape(key_shape)
    
    return query, key

def rms_norm(
    scale_LD: jax.Array, # jnp.float32
    x_LD: jax.Array, 
    eps: jax.Array = jnp.array(1e-5)
) -> jax.Array:
    t_LD, dtype = x_LD.astype(jnp.float32), x_LD.dtype
    t_LD = t_LD * jax.lax.rsqrt(jnp.mean(t_LD ** 2, axis=-1, keepdims=True) + eps)
    return ( scale_LD * t_LD).astype(dtype)

def sdpa(
    Q_HMD: jax.Array,
    K_KMD: jax.Array,
    V_KMD: jax.Array,
    S_HM: jax.Array,
    sm_scale: float,
    sliding_window: int = 0,
) -> jax.Array:
    n_tokens = Q_HMD.shape[0]
    K_HMD = jnp.repeat(K_KMD, Q_HMD.shape[2], axis=1)
    V_HMD = jnp.repeat(V_KMD, Q_HMD.shape[2], axis=1)
    
    S_HMD1 = rearrange(S_HM, 'h m -> h m 1 1')
    S_HMD1 = jnp.repeat(S_HMD1, n_tokens, axis=2)
    
    QK_HMPQ = jnp.einsum('Qhmd, Khmd -> hmqk', Q_HMD, K_HMD)
    QK_HMPQ *= sm_scale
    
    mask = jnp.triu(jnp.full((n_tokens, n_tokens), -jnp.inf), k=1)
    if sliding_window > 0:
        mask += jnp.tril(jnp.full((n_tokens, n_tokens), -jnp.inf), k=-sliding_window)
    
    QK_HMPQ += mask[None, None, :, :]
    QK_HMPQ = jnp.concatenate([QK_HMPQ, S_HMD1], axis=-1)
    
    W_HMPQ = jax.nn.softmax(QK_HMPQ, axis=-1)
    W_HMPQ = W_HMPQ[..., :-1]
    
    attn = jnp.einsum("hmqk, khmd -> qhmd", W_HMPQ, V_HMD)
    return rearrange(attn, 'q h m d -> q (h m d)')

def attention_block(
    norm_weight_D: jax.Array,
    qkv_weight_QKV_D: jax.Array,
    out_weight_D_QKV: jax.Array,
    sinks_HM: jax.Array,
    x_QD: jax.Array,
    layer_idx: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    sliding_window: int,
    rope,
) -> jax.Array:
    normed_x_QD = rms_norm(norm_weight_D, x_QD, 1e-5)
    
    qkv_QKV_Q = qkv_weight_QKV_D @ normed_x_QD.T
    
    q_end = num_attention_heads * head_dim
    k_end = q_end + (num_key_value_heads * head_dim)
    
    q_flat_QhD_Q = qkv_QKV_Q[:q_end]  # Query: [q_heads * head_dim, seq_len]
    k_flat_KhD_Q = qkv_QKV_Q[q_end:k_end]  # Key: [kv_heads * head_dim, seq_len] 
    v_flat_KhD_Q = qkv_QKV_Q[k_end:]  # Value: [kv_heads * head_dim, seq_len]

    groups_per_head = num_attention_heads // num_key_value_heads
    q_QHMD = rearrange(
        q_flat_QhD_Q, 
        '(H M D) Q -> Q H M D', 
        H=num_key_value_heads, 
        M=groups_per_head,
        D=head_dim
    )
    
    k_QHD = rearrange(
        k_flat_KhD_Q, 
        '(H D) Q -> Q H D', 
        H=num_key_value_heads, 
        D=head_dim
    )
    v_QHD = rearrange(
        v_flat_KhD_Q, 
        '(H D) Q -> Q H D', 
        H=num_key_value_heads, 
        D=head_dim
    )

    q_rope_QHMD, k_rope_QHD = rope(q_QHMD, k_QHD)
    
    sm_scale = 1 / jnp.sqrt(head_dim)
    sliding_window_mask = sliding_window if layer_idx % 2 == 0 else 0
    
    attn_output_QD = sdpa(q_rope_QHMD, k_rope_QHD, v_QHD, sinks_HM, sm_scale, sliding_window_mask)
    
    output_proj_QD = out_weight_D_QKV @ attn_output_QD.T
    return x_QD + output_proj_QD.T


def swiglu(x_BD: jax.Array, alpha: float = 1.702, limit: float = 7.0) -> jax.Array:
    x_glu, x_linear = x_BD[..., ::2], x_BD[..., 1::2]
    x_glu = jnp.clip(x_glu, a_max=limit)
    x_linear = jnp.clip(x_linear, a_min=-limit, a_max=limit)
    out_glu = x_glu * jax.nn.sigmoid(alpha * x_glu)
    return out_glu * (x_linear + 1)


def mlp_block(
    norm_weight_D: jax.Array,
    gate_weight_WD: jax.Array,
    mlp1_weight_EID: jax.Array,
    mlp1_bias_EI: jax.Array,
    mlp2_weight_EDI: jax.Array,
    mlp2_bias_ED: jax.Array,
    x_QD: jax.Array,
    experts_per_token: int,
    swiglu_limit: float,
) -> jax.Array:
    normed_x_QD = rms_norm(norm_weight_D, x_QD, 1e-5)
    
    gate_logits_QW = gate_weight_WD @ normed_x_QD.T
    
    expert_weights_QE, expert_indices_QE = jax.lax.topk(gate_logits_QW.T, k=experts_per_token)
    expert_weights_QE = jax.nn.softmax(expert_weights_QE, axis=1)

    selected_mlp1_weights_QED = jnp.take(mlp1_weight_EID, expert_indices_QE, axis=0)
    mlp1_output_QE = jnp.einsum("qed,qd->qe", selected_mlp1_weights_QED, normed_x_QD)
    mlp1_output_QE += jnp.take(mlp1_bias_EI, expert_indices_QE, axis=0)

    activated_QE = swiglu(mlp1_output_QE, limit=swiglu_limit)

    selected_mlp2_weights_QED = jnp.take(mlp2_weight_EDI, expert_indices_QE, axis=0)
    mlp2_output_QE = jnp.einsum("qed,qe->qd", selected_mlp2_weights_QED, activated_QE)
    mlp2_output_QE += jnp.take(mlp2_bias_ED, expert_indices_QE, axis=0)
    
    final_output_QD = jnp.einsum("qe,qed->qd", expert_weights_QE, mlp2_output_QE)

    return x_QD + final_output_QD

def transformer_block(
    attn_norm_scale: jax.Array,
    qkv_weight: jax.Array,
    out_weight: jax.Array,
    sinks: jax.Array,
    mlp_norm_scale: jax.Array,
    gate_weight: jax.Array,
    mlp1_weight: jax.Array,
    mlp1_bias: jax.Array,
    mlp2_weight: jax.Array,
    mlp2_bias: jax.Array,
    x: jax.Array,
    layer_idx: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    sliding_window: int,
    experts_per_token: int,
    swiglu_limit: float,
    config: ModelConfig,
) -> jax.Array:
    attn_out = attention_block(
        attn_norm_scale,
        qkv_weight,
        out_weight,
        sinks,
        x,
        layer_idx,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        sliding_window,
        config,
    )
    
    mlp_out = mlp_block(
        mlp_norm_scale,
        gate_weight,
        mlp1_weight,
        mlp1_bias,
        mlp2_weight,
        mlp2_bias,
        attn_out,
        experts_per_token,
        swiglu_limit,
    )
    
    return mlp_out

@jax.jit
def transformer(
    params: ModelParams,
    input_ids_Q: jax.Array,
    config: ModelConfig,
) -> jax.Array:
    x_QD = params.embedding_weight[input_ids_Q]
    
    def scan_fn(carry, layer_weights):
        x_QD = carry
        layer_idx, (attn_norm_scale, qkv_weight, out_weight, sinks,
                   mlp_norm_scale, gate_weight, mlp1_weight, mlp1_bias,
                   mlp2_weight, mlp2_bias) = layer_weights
        
        x_QD = transformer_block(
            attn_norm_scale,
            qkv_weight,
            out_weight,
            sinks,
            mlp_norm_scale,
            gate_weight,
            mlp1_weight,
            mlp1_bias,
            mlp2_weight,
            mlp2_bias,
            x_QD,
            layer_idx,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.sliding_window,
            config.experts_per_token,
            config.swiglu_limit,
            config,
        )
        return x_QD, None
    
    layer_indices = jnp.arange(config.num_hidden_layers)
    layer_weights = (
        layer_indices,
        (params.attn_norm_scale,
         params.qkv_weight,
         params.out_weight,
         params.sinks,
         params.mlp_norm_scale,
         params.gate_weight,
         params.mlp1_weight,
         params.mlp1_bias,
         params.mlp2_weight,
         params.mlp2_bias)
    )
    
    x_QD, _ = jax.lax.scan(scan_fn, x_QD, layer_weights, axis=0)
    
    x_QD = rms_norm(params.norm_scale, x_QD, 1e-5)
    logits_QV = params.unembedding_weight @ x_QD.T
    
    return logits_QV.T


# def build_model(config: ModelConfig, weights: dict) -> ModelParams:
#     qkv_size = config.head_dim * (config.num_attention_heads + 2 * config.num_key_value_heads)
    
#     # Stack layer weights from dictionary into arrays with leading layer dimension
#     attn_norm_weights = []
#     qkv_weights = []
#     out_weights = []
#     sinks_list = []
#     mlp_norm_weights = []
#     gate_weights = []
#     mlp1_weights = []
#     mlp1_biases = []
#     mlp2_weights = []
#     mlp2_biases = []
    
#     for i in range(config.num_hidden_layers):
#         attn_norm_weights.append(weights[f"block.{i}.attn.norm.scale"])
#         qkv_weights.append(weights[f"block.{i}.attn.qkv.weight"])
#         out_weights.append(weights[f"block.{i}.attn.out.weight"])
#         sinks_list.append(weights[f"block.{i}.attn.sinks"])
        
#         mlp_norm_weights.append(weights[f"block.{i}.mlp.norm.scale"])
#         gate_weights.append(weights[f"block.{i}.mlp.gate.weight"])
#         mlp1_weights.append(weights[f"block.{i}.mlp.mlp1_weight"])
#         mlp1_biases.append(weights[f"block.{i}.mlp.mlp1_bias"])
#         mlp2_weights.append(weights[f"block.{i}.mlp.mlp2_weight"])
#         mlp2_biases.append(weights[f"block.{i}.mlp.mlp2_bias"])
    
#     return ModelParams(
#         embedding_weight=weights["embedding.weight"],
        
#         attn_norm_scale=jnp.stack(attn_norm_weights),
#         qkv_weight=jnp.stack(qkv_weights),
#         out_weight=jnp.stack(out_weights),
#         sinks=jnp.stack(sinks_list),
        
#         mlp_norm_scale=jnp.stack(mlp_norm_weights),
#         gate_weight=jnp.stack(gate_weights),
#         mlp1_weight=jnp.stack(mlp1_weights),
#         mlp1_bias=jnp.stack(mlp1_biases),
#         mlp2_weight=jnp.stack(mlp2_weights),
#         mlp2_bias=jnp.stack(mlp2_biases),
        
#         norm_scale=weights["norm.scale"],
#         unembedding_weight=weights["unembedding.weight"],
#     )