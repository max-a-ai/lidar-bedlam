"""Graphormer blocks of LiDAR-HMR's mesh regression network.

A port of the cascaded graph transformer (Mesh Graphormer layers with a
tiny hidden size of 24) that LiDAR-HMR runs from 24 joints to 1,946
vertices before two linear upsamplings to the 6,890 SMPL vertices. Each
level attends over its mesh vertices plus the point tokens, then applies
a graph residual block on the vertices with the level's adjacency.

The adjacency is a dense buffer here (the largest is 1,946 x 1,946);
the original's sparse matmul is what blocked half precision. Attention
uses :func:`torch.nn.functional.scaled_dot_product_attention`. Parameter
names mirror the original tree so its state dict loads unchanged.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

HIDDEN = 24
HEADS = 3
INTERMEDIATE = 64
FEATURE_DIM = 48
LAYERS = 2
LAYER_NORM_EPS = 1e-12
#: vertices per graphormer level, coarse to fine, then the mesh layer
LEVEL_VERTICES = (24, 45, 83, 155, 294, 552, 1040, 1946)
UP1_VERTICES, UP2_VERTICES = 3679, 6890
#: the position-embedding tables were sized for 1,024 point tokens
MAX_POINT_TOKENS = 1024


class GraphLinear(nn.Module):
    """1x1 convolution over a (B, C, V) layout, as in Graphormer."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.empty(out_channels, in_channels))
        self.b = nn.Parameter(torch.empty(out_channels))

    def forward(self, x: Tensor) -> Tensor:
        """x (B, in, V) -> (B, out, V)."""
        return torch.matmul(self.W[None], x) + self.b[None, :, None]


class GraphConvolution(nn.Module):
    """Dense GCN layer: adj @ (x W) + b."""

    adj: Tensor

    def __init__(
        self, in_features: int, out_features: int, adj: Tensor
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.register_buffer("adj", adj.float(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """x (B, V, in) -> (B, V, out)."""
        support = torch.matmul(x, self.weight)
        return torch.matmul(self.adj.to(support.dtype), support) + self.bias


class GraphResBlock(nn.Module):
    """Bottleneck graph residual block on the vertex tokens."""

    def __init__(self, channels: int, adj: Tensor) -> None:
        super().__init__()
        half = channels // 2
        self.lin1 = GraphLinear(channels, half)
        self.conv = GraphConvolution(half, half, adj)
        self.lin2 = GraphLinear(half, channels)
        self.pre_norm = nn.LayerNorm(channels, eps=LAYER_NORM_EPS)
        self.norm1 = nn.LayerNorm(half, eps=LAYER_NORM_EPS)
        self.norm2 = nn.LayerNorm(half, eps=LAYER_NORM_EPS)

    def forward(self, x: Tensor) -> Tensor:
        """x (B, V, C) -> (B, V, C)."""
        y = self.lin1(F.relu(self.pre_norm(x)).transpose(1, 2)).transpose(1, 2)
        y = self.conv(F.relu(self.norm1(y)))
        y = self.lin2(F.relu(self.norm2(y)).transpose(1, 2)).transpose(1, 2)
        out: Tensor = x + y
        return out


class BertSelfAttention(nn.Module):
    """Multi-head self-attention without mask or dropout."""

    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)

    def forward(self, x: Tensor) -> Tensor:
        """x (B, L, C) -> (B, L, C)."""
        b, n, c = x.shape
        q = self.query(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        k = self.key(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        v = self.value(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(b, n, c)


class BertSelfOutput(nn.Module):
    """Projection, residual, layer norm."""

    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(HIDDEN, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=LAYER_NORM_EPS)

    def forward(self, x: Tensor, residual: Tensor) -> Tensor:
        """LayerNorm(dense(x) + residual)."""
        out: Tensor = self.LayerNorm(self.dense(x) + residual)
        return out


class BertAttention(nn.Module):
    """Self-attention sublayer."""

    def __init__(self) -> None:
        super().__init__()
        self.self = BertSelfAttention(HIDDEN, HEADS)
        self.output = BertSelfOutput()

    def forward(self, x: Tensor) -> Tensor:
        """Attention with residual."""
        out: Tensor = self.output(self.self(x), x)
        return out


class BertIntermediate(nn.Module):
    """Feed-forward expansion with GELU."""

    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(HIDDEN, INTERMEDIATE)

    def forward(self, x: Tensor) -> Tensor:
        """gelu(dense(x))."""
        return F.gelu(self.dense(x))


class BertOutput(nn.Module):
    """Feed-forward contraction, residual, layer norm."""

    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(INTERMEDIATE, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=LAYER_NORM_EPS)

    def forward(self, x: Tensor, residual: Tensor) -> Tensor:
        """LayerNorm(dense(x) + residual)."""
        out: Tensor = self.LayerNorm(self.dense(x) + residual)
        return out


class GraphormerLayer(nn.Module):
    """Attention over all tokens, graph conv over the vertex tokens."""

    def __init__(self, adj: Tensor) -> None:
        super().__init__()
        self.num_vertices = adj.shape[0]
        self.attention = BertAttention()
        self.graph_conv = GraphResBlock(HIDDEN, adj)
        self.intermediate = BertIntermediate()
        self.output = BertOutput()

    def forward(self, x: Tensor) -> Tensor:
        """x (B, V + N, C) -> (B, V + N, C)."""
        a = self.attention(x)
        v = self.num_vertices
        a = torch.cat([self.graph_conv(a[:, :v]), a[:, v:]], dim=1)
        out: Tensor = self.output(self.intermediate(a), a)
        return out


class GraphormerEncoder(nn.Module):
    """Stack of layers."""

    def __init__(self, adj: Tensor) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [GraphormerLayer(adj) for _ in range(LAYERS)]
        )

    def forward(self, x: Tensor) -> Tensor:
        """Run every layer."""
        for layer in self.layer:
            x = layer(x)
        return x


class EncoderBlock(nn.Module):
    """Token embedding plus position embedding, then the encoder."""

    def __init__(self, adj: Tensor) -> None:
        super().__init__()
        self.encoder = GraphormerEncoder(adj)
        self.position_embeddings = nn.Embedding(
            MAX_POINT_TOKENS + adj.shape[0], HIDDEN
        )
        self.img_embedding = nn.Linear(FEATURE_DIM, HIDDEN)

    def forward(self, x: Tensor) -> Tensor:
        """x (B, L, 48) -> (B, L, 24)."""
        pos = torch.arange(x.shape[1], device=x.device)
        h = self.position_embeddings(pos)[None] + self.img_embedding(x)
        out: Tensor = self.encoder(h)
        return out


class Graphormer(nn.Module):
    """One level: encoder block, output projection and a residual path."""

    def __init__(self, adj: Tensor) -> None:
        super().__init__()
        self.bert = EncoderBlock(adj)
        self.cls_head = nn.Linear(HIDDEN, FEATURE_DIM)
        self.residual = nn.Linear(FEATURE_DIM, FEATURE_DIM)

    def forward(self, x: Tensor) -> Tensor:
        """x (B, L, 48) -> (B, L, 48)."""
        out: Tensor = self.cls_head(self.bert(x)) + self.residual(x)
        return out


class MeshCascade(nn.Module):
    """Joints -> coarse-to-fine vertex tokens -> 6,890 vertices.

    ``adj`` holds the eight level adjacencies (seven cascade levels and
    the mesh layer), ``par_index[i]`` maps every vertex of level ``i + 1``
    to its parent at level ``i`` and ``first_child[i]`` says which of the
    two children a vertex is (the two take different MLPs).
    """

    def __init__(
        self,
        adj: list[Tensor],
        par_index: list[Tensor],
        first_child: list[Tensor],
    ) -> None:
        super().__init__()
        if [a.shape[0] for a in adj] != list(LEVEL_VERTICES):
            msg = f"unexpected level sizes {[a.shape[0] for a in adj]}"
            raise ValueError(msg)
        self.fc = nn.Sequential(
            nn.Linear(15 * 3, 1024),
            nn.Linear(1024, LEVEL_VERTICES[0] * FEATURE_DIM),
        )
        self.location_decoder = nn.Sequential(
            nn.Linear(FEATURE_DIM, 16), nn.Linear(16, 3)
        )
        self.nl1 = nn.Sequential(
            nn.Linear(FEATURE_DIM, 2 * FEATURE_DIM),
            nn.Linear(2 * FEATURE_DIM, FEATURE_DIM),
        )
        self.nl2 = nn.Sequential(
            nn.Linear(FEATURE_DIM, 2 * FEATURE_DIM),
            nn.Linear(2 * FEATURE_DIM, FEATURE_DIM),
        )
        self.p2m_ = nn.ModuleList([Graphormer(a) for a in adj[:-1]])
        self.mesh_layer = Graphormer(adj[-1])
        self.up1 = nn.Linear(LEVEL_VERTICES[-1], UP1_VERTICES)
        self.up2 = nn.Linear(UP1_VERTICES, UP2_VERTICES)
        for i, (par, first) in enumerate(
            zip(par_index, first_child, strict=True)
        ):
            if par.shape[0] != LEVEL_VERTICES[i + 1]:
                msg = f"par_index[{i}] has {par.shape[0]} rows"
                raise ValueError(msg)
            self.register_buffer(
                f"par_index_{i}", par.long(), persistent=False
            )
            self.register_buffer(
                f"first_child_{i}", first.bool(), persistent=False
            )

    def forward(self, pose: Tensor, feat: Tensor) -> tuple[Tensor, Tensor]:
        """Vertices (B, 6890, 3) and vertex features (B, 6890, 48) from
        the 15 joints (B, 15, 3) and the point features (B, N, 48)."""
        b, n = feat.shape[:2]
        tokens = self.fc(pose.reshape(b, -1)).reshape(b, LEVEL_VERTICES[0], -1)
        tokens = torch.cat([tokens, feat], dim=1)
        for i, layer in enumerate(self.p2m_):
            out = layer(tokens)
            par: Tensor = getattr(self, f"par_index_{i}")
            first: Tensor = getattr(self, f"first_child_{i}")
            parent_feat = out[:, par]
            mid = torch.where(
                first[None, :, None],
                self.nl2(parent_feat),
                self.nl1(parent_feat),
            )
            tokens = torch.cat([mid, out[:, -n:]], dim=1)
        mid = self.mesh_layer(tokens)[:, : LEVEL_VERTICES[-1]]
        sub = self.up2(self.up1(mid.transpose(1, 2)))
        vert_feat = sub.transpose(1, 2)
        mesh: Tensor = self.location_decoder(vert_feat)
        return mesh, vert_feat
