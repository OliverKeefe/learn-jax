import jax
import jax.numpy as jnp

from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental import mesh_utils

import flax.nnx as nnx
import optax

import attention_config


class TransformerBlock(nnx.Module):
    """
    A single transformer block.
    
    Each Transformer block processes input sequences via self-attention and feed-forward neural networks.

    Args:
        embed_dim (int): Embedding dimensionality.
        num_heads (int): Number of attention heads.
        ff_dim (int): Dimensionality of the feed-forward network.
        rngs (flax.nnx.Rngs): A Flax NNX stream of JAX PRNG keys.
        rate (float): Dropout rate. Defaults to 0.1.
        mesh: (Mesh): Hardware resources available within scope.
    """
    def __init__(self, embed_dim: int, num_heads: int,
                 ff_dim: int, *, rngs: nnx.Rngs, rate: float=0.1, mesh: Mesh):
        # Multi-Head Attention (MHA)
        # Specifies tensor sharding, depending on mesh config.
        # where weights are sharded across devices for parallel comp.
        self.mesh = mesh

        self.mha = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.xavier_uniform(),
                NamedSharding(mesh, P(None, 'model'))
            ),
            bias_init=nnx.with_paritioning(
                nnx.initializers.zeros_init(),
                NamedSharding(mesh, P('model'))
            ),
            rngs=rngs
        )

        self.dropout1 = nnx.Dropout(rate=rate)

        self.layer_norm1 = nnx.LayerNorm(
            epsilon=1e-6,
            num_features=embed_dim,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones_init(),
                NamedSharding(mesh, P('model'))
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(),
                NamedSharding(mesh, P('model'))
            ),
            rngs=rngs

        )

        # The first linear transformation for the feed-forward network with `flax.nnx.Linear`.
        self.linear1 = nnx.Linear(
            in_features=embed_dim,
            out_features=ff_dim,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.xavier_uniform(),
                NamedSharding(mesh, P(None, 'model'))
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(),
                NamedSharding(mesh, P('model'))
            ),
            rngs=rngs
        )

        # The second linear transformation for the feed-forward network with `flax.nnx.Linear`.
        self.linear2 = nnx.Linear(
            in_features=ff_dim,
            out_features=embed_dim,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.xavier_uniform(),
                NamedSharding(mesh, P(None, 'model'))
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(),
                NamedSharding(mesh, P('model'))
            ),
            rngs=rngs)

        # The second dropout with `flax.nnx.Dropout`.
        self.dropout2 = nnx.Dropout(rate=rate)

        # Second layer normalization with `flax.nnx.LayerNorm`.
        self.layer_norm2 = nnx.LayerNorm(
            epsilon=1e-6,
            num_features=embed_dim,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones_init(),
                NamedSharding(mesh, P(None, 'model'))
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(),
                NamedSharding(mesh, P(None, 'model'))
            ),
            rngs=rngs)

    # Apply transformer block to input sequence.
    def __call__(self, inputs, training: bool=False):
        input_shape = inputs.shape
        _, seq_len, _ = input_shape

        # Instantiate causal attention mask
        mask = attention_config.causal_attention_mask(seq_len)

        # Apply Multi-Head Attention with causal attention mask.
        attention_output = self.mha(
            inputs_q=inputs,
            mask=mask,
            decode=False
        )

        attention_output = self.dropout1(attention_output, deterministic=not training)
        out1 = self.layer_norm1(inputs + attention_output)
        ffn_output = self.linear1(out1)
        ffn_output = nnx.relu(ffn_output)
        ffn_output = self.linear2(ffn_output)
        ffn_output = self.dropout2(ffn_output, deterministic=not training)

        return self.layer_norm2(out1 + ffn_output)

