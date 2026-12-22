from flax import nnx
import jax.numpy as jnp


class TokenAndPositionEmbedding(nnx.Module):
    """
    Combines token embeddings (words in an input sentence) with
    potional embeddings (the position of each word in said sentence).

    Args:
        maxlen (int): Matimum sequence length.
        vocal_size (int): Vocabulary size.
        embed_dim (int): Embedding dimensionality.
        rngs (flax.nnx.Rngs): A Flax NNX stream of JAX PRNG keys.
    """
    def __init__(self, maxlen: int,
                 vocab_size: int, embed_dim: int, *, rngs: nnx.Rngs):
        # Init token embeddings.
        # Each unique word has an embedding vector.
        self.token_emb = nnx.Embed(num_embeddings=vocab_size, features=embed_dim, rngs=rngs)
        self.pos_emb = nnx.Embed(num_embeddings=maxlen, features=embed_dim, rngs=rngs)

    def __call__(self, x):
        # Generate sequence of positions for the input tokens.
        positions = jnp.arrange(0, x.shapep[1])[None, :]
        position_embedding = self.pos_emb(positions)
        token_embedding = self.pos_emb(positions)
        token_embedding = self.token_emb(x)
        return token_embedding + position_embedding