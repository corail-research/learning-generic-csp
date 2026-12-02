"""GINE for compact incidence graphs, with a row-aware encoder for packed literals."""
import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from .compact_graph import OP, OPERATIONS, ROLE, UNARY, edge_fields, literal_cells, upgrade_compact_graph


def mlp(inputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden))


def magnitude(values):
    values = torch.nan_to_num(values.float())
    return values.sign() * torch.log1p(values.abs())


def as_float(words, kinds):
    # Convert to neural features only here. The stored integer and real words are exact.
    real_values = words.contiguous().view(torch.float64)
    return torch.where(kinds == 1, real_values.float(), words.float())


def exact_channels(values):
    """Eight base-256 digits of a signed word, exactly representable even in bfloat16."""
    shifts = torch.arange(0, 64, 8, device=values.device)
    return ((values.long()[:, None] >> shifts) & 255).float() / 256


def cell_features(words, kinds, column, exact):
    features = torch.stack((magnitude(as_float(words, kinds)), (kinds == 2).float(), magnitude(column)), dim=1)
    if exact:
        features = torch.cat((features, (kinds == 1).float()[:, None], exact_channels(words), exact_channels(column)), dim=1)
    return features


def edge_features(weight, slot, exact):
    features = torch.stack((magnitude(weight), magnitude(slot)), dim=1)
    if exact:
        features = torch.cat((features, exact_channels(weight), exact_channels(slot)), dim=1)
    return features


def read_payload(data, hidden, cell_encoder, row_encoder, exact=False):
    words, kinds = literal_cells(data)
    rows, widths = data.shapes.long().unbind(1)
    owner = torch.repeat_interleave(data.payload_index, rows)
    row_width = torch.repeat_interleave(widths, rows)
    row = torch.repeat_interleave(torch.arange(owner.numel(), device=owner.device), row_width)
    start = row_width.cumsum(0) - row_width
    col = torch.arange(row.numel(), device=row.device) - start[row]
    # Keep column identity through the cell MLP and tuple identity through the row MLP.
    features = cell_features(words, kinds, col, exact)
    embedded = cell_encoder(features)
    tuples = hidden.new_zeros((owner.numel(), hidden.size(1))).index_add_(0, row, embedded)
    result = torch.zeros_like(hidden).index_add_(0, owner, row_encoder(tuples))
    base, use = data.edge_index[:, data.role == ROLE.index("relation")].long()
    return result.index_add(0, use, result[base])


class CompactGNN(nn.Module):
    def __init__(self, hidden=64, depth=3, exact_numeric=False):
        super().__init__()
        self.exact_numeric = exact_numeric
        self.node_type = nn.Embedding(len(OPERATIONS) - 1, hidden)
        self.unary = nn.Embedding(len(UNARY), hidden)
        self.role = nn.Embedding(len(ROLE), hidden)
        self.direction = nn.Parameter(torch.zeros(hidden))
        self.edge_numeric = mlp(18 if exact_numeric else 2, hidden)
        self.cell_encoder = mlp(20 if exact_numeric else 3, hidden)
        self.row_encoder = mlp(hidden, hidden)
        self.layers = nn.ModuleList(GINEConv(mlp(hidden, hidden), train_eps=True) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(depth))
        self.readout = mlp(hidden, hidden)
        self.logit = nn.Linear(2 * hidden, 1)

    def forward(self, data):
        data = upgrade_compact_graph(data)
        # A named call receives its identity from its ordered UTF-8 payload.
        # Known operation embeddings retain their original indices.
        named = data.op == OP["named_call"]
        h = self.node_type(data.op.masked_fill(named, 0).long()).masked_fill(named[:, None], 0)
        h = h + read_payload(data, h, self.cell_encoder, self.row_encoder, self.exact_numeric)
        dynamic = data.role != ROLE.index("relation")
        indices = data.edge_index[:, dynamic].long()
        src, dst = indices
        default = data.default_transform[dst]
        transform = data.transform[dynamic]
        op = torch.where(transform == 0, default, transform)
        weight, slot = edge_fields(data)
        features = edge_features(weight[dynamic], slot[dynamic], self.exact_numeric)
        roles = data.role[dynamic].long()
        edge = self.role(roles) + self.unary(op.long()) + self.edge_numeric(features)
        if data.named_default_index.numel():
            symbol, owner = data.named_default_index
            defaults = torch.zeros_like(h).index_add(0, owner, h[symbol])
            edge = edge + defaults[dst] * (roles == ROLE.index("arg"))[:, None]
        directions = torch.cat((indices, torch.stack((dst, src))), dim=1)
        directed = (roles != ROLE.index("binary_ne")) & (roles != ROLE.index("binary_eq"))
        attrs = torch.cat((edge, edge + directed[:, None] * self.direction), dim=0)
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + layer(h, directions, attrs)).relu()
        votes = self.readout(h)
        pooled = torch.cat((global_mean_pool(votes, data.batch), global_max_pool(votes, data.batch)), dim=1)
        return self.logit(pooled).flatten()
