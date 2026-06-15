"""
Построение графа из observation (раздел 3.4 диплома, Алгоритм 2)

obs_to_graph_det - детерминированный baseline (порог по евклидову расстоянию).
obs_to_graph_rgg - sigma-RGG: разреженный граф, edge_attr = вероятность ребра p(e)
"""
import numpy as np
import torch


def obs_to_graph_det(obs_np, n_wp, n_obs, threshold=40.0, grid=100.0):
    """детерминированный baseline. Препятствия и fail_counts игнорируются;
    ребро добавляется, если евклидово расстояние < threshold"""
    pos_agent = obs_np[:2] * grid
    wp_flat = obs_np[2:2 + 2 * n_wp]
    waypoints = wp_flat.reshape(n_wp, 2) * grid
    visited = obs_np[2 + 2 * n_wp: 2 + 3 * n_wp]
    fail_counts_norm = obs_np[2 + 3 * n_wp + 2 * n_obs: 2 + 4 * n_wp + 2 * n_obs]

    all_pos = np.vstack([pos_agent[None, :], waypoints])
    n_nodes = n_wp + 1

    src_list, dst_list = [], []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            d = float(np.linalg.norm(all_pos[i] - all_pos[j]))
            if d < threshold:
                src_list.append(i)
                dst_list.append(j)

    # Вырожденный случай (ни одно ребро не прошло порог): добавляем self-loops,
    # чтобы GATConv не падал на пустом edge_index. В рабочей конфигурации не
    # срабатывает; граф разрежен по правилу порога, а не "из петель"
    if len(src_list) == 0:
        src_list = list(range(n_nodes))
        dst_list = list(range(n_nodes))

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    node_feats = []
    for i in range(n_nodes):
        is_agent = 1.0 if i == 0 else 0.0
        v = 0.0 if i == 0 else float(visited[i - 1])
        node_feats.append([
            all_pos[i, 0] / grid, all_pos[i, 1] / grid,
            is_agent, v, 0.0, 0.0,   # fail и mean_p_out зануляются (det их не учитывает)
        ])
    x = torch.tensor(node_feats, dtype=torch.float32)
    return x, edge_index


def obs_to_graph_rgg(obs_np, n_wp, n_obs, sigma, obs_radius=6.0,
                     grid=100.0, p_threshold=0.4):
    """σ-RGG граф из observation
    Узлы: позиция агента + waypoints. Рёбра: только при p(e_ij) >= p_threshold
    edge_attr = p(e_ij). Признак узла включает среднюю p
    исходящих рёбер (mean_p_out)"""
    pos_agent = obs_np[:2] * grid
    wp_flat = obs_np[2:2 + 2 * n_wp]
    waypoints = wp_flat.reshape(n_wp, 2) * grid
    visited = obs_np[2 + 2 * n_wp: 2 + 3 * n_wp]
    obs_flat = obs_np[2 + 3 * n_wp: 2 + 3 * n_wp + 2 * n_obs]
    obstacles = obs_flat.reshape(n_obs, 2) * grid
    fail_counts_norm = obs_np[2 + 3 * n_wp + 2 * n_obs: 2 + 4 * n_wp + 2 * n_obs]

    all_pos = np.vstack([pos_agent[None, :], waypoints])
    n_nodes = n_wp + 1

    p_matrix = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            p_from, p_to = all_pos[i], all_pos[j]
            d = float(np.linalg.norm(p_to - p_from))
            p = float(np.exp(-d * d / (2.0 * sigma * sigma)))
            for obs_pos in obstacles:
                seg = p_to - p_from
                seg_len_sq = float(np.dot(seg, seg))
                if seg_len_sq < 1e-12:
                    d_seg = float(np.linalg.norm(obs_pos - p_from))
                else:
                    t = max(0.0, min(1.0, float(np.dot(obs_pos - p_from, seg)) / seg_len_sq))
                    closest = p_from + t * seg
                    d_seg = float(np.linalg.norm(obs_pos - closest))
                if d_seg < obs_radius:
                    p *= max(d_seg / obs_radius, 0.0)
            p_matrix[i, j] = p

    src_list, dst_list, attr_list = [], [], []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j or p_matrix[i, j] < p_threshold:
                continue
            src_list.append(i)
            dst_list.append(j)
            attr_list.append(p_matrix[i, j])

    # вырожденный случай (граф пуст): self-loops как страховка от падения
    # GATConv. В конфигурации sigma=50, p_threshold=0.4 не срабатывает, т.к.
    # p(d=50)=exp(-0.5)≈0.607 > 0.4. Разреженность - свойство σ-RGG, не петли
    if len(src_list) == 0:
        src_list = list(range(n_nodes))
        dst_list = list(range(n_nodes))
        attr_list = [1.0] * n_nodes

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(attr_list, dtype=torch.float32).unsqueeze(1)

    node_feats = []
    for i in range(n_nodes):
        is_agent = 1.0 if i == 0 else 0.0
        v = 0.0 if i == 0 else float(visited[i - 1])
        fc = 0.0 if i == 0 else float(fail_counts_norm[i - 1])
        mean_p_out = float(p_matrix[i, :].sum() / (n_nodes - 1))
        node_feats.append([
            all_pos[i, 0] / grid, all_pos[i, 1] / grid,
            is_agent, v, fc, mean_p_out,
        ])
    x = torch.tensor(node_feats, dtype=torch.float32)
    return x, edge_index, edge_attr