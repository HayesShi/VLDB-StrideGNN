"""Reference implementation of StrideGNN layout compilation and inference."""

import math

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigsh
import torch
from torch import nn


def compile_layout(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Place vertices in Gray-code order after spectral ordering of components."""
    if num_nodes < 1:
        raise ValueError("num_nodes must be positive")
    source, target = edge_index.detach().cpu().numpy()
    keep = source != target
    adjacency = sparse.csr_matrix(
        (np.ones(keep.sum()), (source[keep], target[keep])),
        shape=(num_nodes, num_nodes),
    )
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.data.fill(1.0)
    _, components = csgraph.connected_components(adjacency, directed=False)
    groups = np.split(
        np.argsort(components, kind="stable"), np.cumsum(np.bincount(components))[:-1]
    )
    groups.sort(key=lambda nodes: (-len(nodes), nodes[0]))

    placement = np.empty(num_nodes, dtype=np.int64)
    offset = 0
    for nodes in groups:
        if len(nodes) > 2:
            subgraph = adjacency[nodes][:, nodes]
            laplacian = csgraph.laplacian(subgraph).tocsr()
            _, vectors = eigsh(
                laplacian + sparse.eye(len(nodes), format="csr") * 1e-3,
                k=2,
                sigma=0.0,
                v0=np.linspace(0.5, 1.5, len(nodes)),
            )
            direction = vectors[:, 1]
            if direction[np.argmax(np.abs(direction))] < 0:
                direction = -direction
            nodes = nodes[np.argsort(direction, kind="stable")]
        ranks = np.arange(offset, offset + len(nodes), dtype=np.int64)
        placement[nodes] = ranks ^ (ranks >> 1)
        offset += len(nodes)
    return torch.from_numpy(placement).to(device=edge_index.device)


def _neighbors(features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    source, target = edge_index
    keep = source != target
    source, target = source[keep], target[keep]
    size = features.shape[0]
    outgoing = source.bincount(minlength=size)[source].to(features.dtype)
    incoming = target.bincount(minlength=size)[target].to(features.dtype)
    weights = (outgoing * incoming).rsqrt()
    adjacency = torch.sparse_coo_tensor(
        torch.stack((target, source)), weights, (size, size)
    ).coalesce()
    return torch.sparse.mm(adjacency, features)


def _rotate90(values: torch.Tensor) -> torch.Tensor:
    """Apply the quarter-turn carrier independently to each coordinate pair."""
    pairs = values.unflatten(-1, (-1, 2))
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)


class _Pair(nn.Module):
    def __init__(self, width: int, heads: int, initial_angle: float):
        super().__init__()
        self.heads = heads
        self.scale = math.sqrt(width)
        self.base = nn.Parameter(torch.full((heads,), float(initial_angle)))
        self.middle_delta = nn.Parameter(torch.zeros(heads))
        self.gate = nn.Linear(2 * width, heads)
        self.direction_gate = nn.Linear(width, heads, bias=False)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.direction_gate.weight)

    def forward(self, left: torch.Tensor, right: torch.Tensor):
        difference = left - right
        gate_input = torch.cat((left + right, difference.abs()), dim=-1)
        score = (self.gate(gate_input) + self.direction_gate(difference)) / self.scale
        angle = self.base + 0.5 * score.tanh()
        tangent = (0.5 * angle).clamp(-1.25, 1.25).tan().unsqueeze(-1)
        sine = (angle.sin() + self.middle_delta.tanh()).unsqueeze(-1)
        u = left.unflatten(-1, (self.heads, -1))
        v = right.unflatten(-1, (self.heads, -1))
        retain = 1 - tangent * sine
        cross = 2 * tangent - tangent.square() * sine
        return ((retain * u + cross * _rotate90(v)).flatten(-2),
                (retain * v + sine * _rotate90(u)).flatten(-2))


class StrideGNN(nn.Module):
    """One block of sparse aggregation followed by XOR-addressed pair stages."""

    def __init__(
        self, input_width: int, width: int, output_width: int,
        max_nodes: int, heads: int, initial_angle: float,
    ):
        super().__init__()
        if min(input_width, width, output_width, max_nodes, heads) < 1:
            raise ValueError("dimensions, max_nodes and heads must be positive")
        if width % (2 * heads):
            raise ValueError("each head must have an even feature width")
        self.max_nodes = max_nodes
        self.self_projection = nn.Linear(input_width, width)
        self.graph_projection = nn.Linear(input_width, width, bias=False)
        self.embed_norm = nn.LayerNorm(width)
        self.mix_norm = nn.LayerNorm(width)
        self.pairs = nn.ModuleList(
            _Pair(width, heads, initial_angle) for _ in range((max_nodes - 1).bit_length())
        )
        self.mix_projection = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Linear(2 * width, width))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output_width))

    def forward(
        self, features: torch.Tensor, edge_index: torch.Tensor, layout: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = features.shape[0]
        if not 1 <= num_nodes <= self.max_nodes:
            raise ValueError("vertex count must be between 1 and max_nodes")
        if layout.shape != (num_nodes,):
            raise ValueError("layout must contain one address per vertex")
        stages = (num_nodes - 1).bit_length()
        capacity = 1 << stages
        hidden = self.self_projection(features)
        hidden = self.embed_norm(hidden + self.graph_projection(_neighbors(features, edge_index)))
        wires = hidden.new_zeros(capacity, hidden.shape[-1]).index_copy(0, layout, hidden)
        mixed = self.mix_norm(wires)
        for stage, pair in enumerate(self.pairs[:stages]):
            stride = 1 << stage
            groups = mixed.reshape(-1, 2, stride, hidden.shape[-1])
            left, right = pair(groups[:, 0], groups[:, 1])
            mixed = torch.stack((left, right), dim=1).reshape_as(mixed)
        wires = wires + self.mix_projection(mixed)
        wires = wires + self.ff(self.ff_norm(wires))
        return self.head(wires.index_select(0, layout))
