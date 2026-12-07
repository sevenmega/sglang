from transformers import DeepseekV4Config


def build_cfg():
    return DeepseekV4Config(
        num_hidden_layers=2,
        hidden_size=256,
        moe_intermediate_size=128,
        num_attention_heads=8,
        head_dim=64,
        q_lora_rank=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        o_groups=2,
        o_lora_rank=32,
        index_n_heads=4,
        index_head_dim=32,
        index_topk=8,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        sliding_window=16,
        vocab_size=1024,
        attention_dropout=0.0,
        layer_types=["compressed_sparse_attention", "heavily_compressed_attention"],
        mlp_layer_types=["hash_moe", "moe"],
    )
