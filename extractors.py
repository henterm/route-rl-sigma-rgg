"""
GAT-энкодеры для политики PPO (раздел 3.4 диплома)

GNNPolicyExtractor      - детерминированный граф (порог по расстоянию)
GNNPolicyExtractorRGG   - sigma-RGG граф с edge_attr = p(e), residual-связи
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from graph import obs_to_graph_det, obs_to_graph_rgg


class GNNPolicyExtractor(BaseFeaturesExtractor):
    """Детерминированный GNN-энкодер (baseline GNN det)"""

    def __init__(self, observation_space, n_waypoints=8, n_obstacles=5,
                 threshold=40.0, grid=100.0, node_emb_dim=16):
        features_dim = (1 + n_waypoints) * node_emb_dim
        super().__init__(observation_space, features_dim)
        self.n_wp = n_waypoints
        self.n_obs = n_obstacles
        self.threshold = threshold
        self.grid = grid
        self.node_emb_dim = node_emb_dim

        self.input_proj = nn.Linear(6, node_emb_dim)  # проекция фич для residual
        self.gat1 = GATConv(node_emb_dim, node_emb_dim, heads=1, add_self_loops=False)
        self.gat2 = GATConv(node_emb_dim, node_emb_dim, heads=1, add_self_loops=False)

    def forward(self, obs):
        device = obs.device
        embs_out = []
        for b in range(obs.shape[0]):
            obs_np = obs[b].detach().cpu().numpy()
            x, edge_index = obs_to_graph_det(
                obs_np, n_wp=self.n_wp, n_obs=self.n_obs,
                threshold=self.threshold, grid=self.grid,
            )
            x = x.to(device, non_blocking=True)
            edge_index = edge_index.to(device, non_blocking=True)

            h0 = self.input_proj(x)
            h1 = F.elu(self.gat1(h0, edge_index))
            h1 = h1 + h0                       # residual
            h2 = self.gat2(h1, edge_index)
            h2 = h2 + h1
            embs_out.append(h2.view(-1))
        return torch.stack(embs_out, dim=0)


class GNNPolicyExtractorRGG(BaseFeaturesExtractor):
    """sigma-RGG GNN-энкодер: edge_attr = p(e), residual-связи (ключевая конфигурация)"""

    def __init__(self, observation_space, n_waypoints=8, n_obstacles=5,
                 sigma=50.0, obs_radius=6.0, grid=100.0, node_emb_dim=16):
        features_dim = (1 + n_waypoints) * node_emb_dim
        super().__init__(observation_space, features_dim)
        self.n_wp = n_waypoints
        self.n_obs = n_obstacles
        self.sigma = sigma
        self.obs_radius = obs_radius
        self.grid = grid
        self.node_emb_dim = node_emb_dim

        self.input_proj = nn.Linear(6, node_emb_dim)
        self.gat1 = GATConv(node_emb_dim, node_emb_dim, heads=1, edge_dim=1, add_self_loops=False)
        self.gat2 = GATConv(node_emb_dim, node_emb_dim, heads=1, edge_dim=1, add_self_loops=False)

    def forward(self, obs):
        device = obs.device
        embs_out = []
        for b in range(obs.shape[0]):
            obs_np = obs[b].detach().cpu().numpy()
            x, edge_index, edge_attr = obs_to_graph_rgg(
                obs_np, n_wp=self.n_wp, n_obs=self.n_obs,
                sigma=self.sigma, obs_radius=self.obs_radius, grid=self.grid,
            )
            x = x.to(device, non_blocking=True)
            edge_index = edge_index.to(device, non_blocking=True)
            edge_attr = edge_attr.to(device, non_blocking=True)

            h0 = self.input_proj(x)
            h1 = F.elu(self.gat1(h0, edge_index, edge_attr=edge_attr))
            h1 = h1 + h0                       # residual
            h2 = self.gat2(h1, edge_index, edge_attr=edge_attr)
            h2 = h2 + h1
            embs_out.append(h2.view(-1))
        return torch.stack(embs_out, dim=0)