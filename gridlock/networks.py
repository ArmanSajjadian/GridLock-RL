"""The two policy networks of the paper ("Two networks"). Both are fully convolutional, so the same weights run on a
board of any width, both use 64 features per cell, and both end in the same heads:

- action head: the car's features at its own front cell (in its own rotation), concatenated with the board-wide
  maximum of each feature in that rotation, through one hidden layer to 3 logits (stay / forward / back);
- value head: board-wide max and mean of the features of all four rotations -> one value per board (every car gets
  the same team reward, so one value per board is exact).

Inputs: X [B, 4, N, N, 7] (the four rotated boards, see gridlock/jax_env.py), rot [B, K] and cell [B, K] (where each
car reads its output). Outputs: logits [B, K, 3] and value [B].
"""
import jax
import jax.numpy as jnp
import flax.linen as nn


def scans(y):
    """For each feature, its maximum over all cells strictly ahead of the cell in each of the four directions."""
    e = jax.lax.cummax(y, axis=2, reverse=True)
    e = jnp.concatenate([e[:, :, 1:], jnp.zeros_like(e[:, :, :1])], 2)
    w = jax.lax.cummax(y, axis=2)
    w = jnp.concatenate([jnp.zeros_like(w[:, :, :1]), w[:, :, :-1]], 2)
    s = jax.lax.cummax(y, axis=1, reverse=True)
    s = jnp.concatenate([s[:, 1:], jnp.zeros_like(s[:, :1])], 1)
    n = jax.lax.cummax(y, axis=1)
    n = jnp.concatenate([jnp.zeros_like(n[:, :1]), n[:, :-1]], 1)
    return jnp.concatenate([e, w, s, n], -1)


class ConvNet(nn.Module):
    """Convolutional network: a 3x3 conv stem, then residual blocks of [3x3 conv -> directional max-scans along the
    row and column (what lies ahead/behind in every lane) -> 1x1 mix]. 275,332 parameters at ch = 64, blocks = 4."""
    ch: int = 64
    blocks: int = 4

    @nn.compact
    def __call__(self, X, rot, cell):
        B, N = X.shape[0], X.shape[2]
        x = X.reshape((B * 4, N, N, X.shape[-1]))
        x = nn.relu(nn.Conv(self.ch, (3, 3), padding="SAME")(x))
        for _ in range(self.blocks):
            y = nn.relu(nn.Conv(self.ch, (3, 3), padding="SAME")(x))
            z = nn.Dense(self.ch)(jnp.concatenate([y, scans(y)], -1))
            x = nn.relu(x + z)
        f = x.reshape(B, 4, N * N, self.ch)
        gmax, gmean = f.max(2), f.mean(2)
        bi = jnp.arange(B)[:, None]
        local = f[bi, rot, cell]                                       # [B, K, ch]
        h = nn.relu(nn.Dense(self.ch)(jnp.concatenate([local, gmax[bi, rot]], -1)))
        logits = nn.Dense(3, kernel_init=nn.initializers.orthogonal(0.01))(h)
        v = nn.relu(nn.Dense(self.ch)(jnp.concatenate([gmax.reshape(B, -1), gmean.reshape(B, -1)], -1)))
        return logits, nn.Dense(1)(v)[:, 0]


class TreeNet(nn.Module):
    """Quadtree U-Net. The board is padded to the next power of two and two 3x3 convs describe each cell's
    neighbourhood. Up: each level merges 2x2 children into a parent (one strided conv, the SAME weights at every
    level) until one root cell summarizes the board. Down: each parent is split back into 2x2 children (shared
    transposed conv), fused with that level's up-pass signal (skip connection), and a shared 3x3 conv mixes
    neighbours. Depth grows as log2(N) on bigger boards; the parameter count (160,452 at ch = 64) does not."""
    ch: int = 64

    @nn.compact
    def __call__(self, X, rot, cell):
        B, N = X.shape[0], X.shape[2]
        x = X.reshape((B * 4, N, N, X.shape[-1]))
        P = 1 << max(0, (N - 1).bit_length())                        # pad to a power of two; padding reads as
        x = jnp.pad(x, ((0, 0), (0, P - N), (0, P - N), (0, 0)))     # outside the board (inside-channel = 0)
        x = nn.relu(nn.Conv(self.ch, (3, 3), padding="SAME")(x))
        x = nn.relu(x + nn.Conv(self.ch, (3, 3), padding="SAME")(x))
        merge = nn.Conv(self.ch, (2, 2), strides=(2, 2), padding="VALID", name="merge")
        split = nn.ConvTranspose(self.ch, (2, 2), strides=(2, 2), padding="VALID", name="split")
        fuse = nn.Dense(self.ch, name="fuse")
        local = nn.Conv(self.ch, (3, 3), padding="SAME", name="local")
        skips, h = [], x
        while h.shape[1] > 1:                                        # up the tree to the root
            skips.append(h)
            h = nn.relu(merge(h))
        for sk in reversed(skips):                                   # back down
            h = nn.relu(split(h))
            h = nn.relu(fuse(jnp.concatenate([h, sk], -1)))
            h = nn.relu(h + local(h))
        f = h[:, :N, :N].reshape(B, 4, N * N, self.ch)
        gmax, gmean = f.max(2), f.mean(2)
        bi = jnp.arange(B)[:, None]
        loc = f[bi, rot, cell]
        hh = nn.relu(nn.Dense(self.ch)(jnp.concatenate([loc, gmax[bi, rot]], -1)))
        logits = nn.Dense(3, kernel_init=nn.initializers.orthogonal(0.01))(hh)
        v = nn.relu(nn.Dense(self.ch)(jnp.concatenate([gmax.reshape(B, -1), gmean.reshape(B, -1)], -1)))
        return logits, nn.Dense(1)(v)[:, 0]


def make_net(arch):
    """arch: "tree" (quadtree U-Net) or "conv" (convolutional network)."""
    return {"tree": TreeNet, "conv": ConvNet}[arch]()
