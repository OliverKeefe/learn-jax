def causal_attention_mask(seq_len):
    """
    Defines a triangular mask for causal attention.
    """
    return jnp.tril(jnp.ones((seq_len, seq_len)))
