import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
import numpy as np

class KNNBuilder:
    """
    自适应KNN构建器，支持多种距离度量
    """
    pass


class GNNFeatureExtractor(nn.Module):
    """
    多层几何感知GNN特征提取器
    """
    pass
    
"""
我负责的部分
"""

class GraphAttentionTransformer(nn.Module):
    """
    图注意力Transformer编码器
    使用余弦距离或混合距离构建语义拓扑
    """
    def __init__(self, local_dim=256, d_model=512, n_heads=8, k_neighbors=16, 
                 knn_mode='cosine', reduce_dim=8, mixed_weights=(0.7, 0.3)):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.k = k_neighbors
        
        # 输入嵌入层
        self.embed_linear = nn.Linear(3 + local_dim, d_model)
        
        # 查询、键、值变换矩阵
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        
        # 边偏差MLP
        self.edge_mlp = nn.Sequential(
            nn.Linear(9, 64),  # [p_i, p_j, p_j-p_i] -> 9维
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 输出层
        self.out_linear = nn.Linear(d_model, d_model)
        
        # 语义KNN构建器
        if knn_mode == 'mixed':
            self.knn_builder = KNNBuilder(
                mode='mixed', 
                reduce_dim=reduce_dim,
                geo_weight=mixed_weights[0],
                sem_weight=mixed_weights[1]
            )
        else:
            self.knn_builder = KNNBuilder(
                mode=knn_mode, 
                reduce_dim=reduce_dim
            )

    def forward(self, local_features, points):
        B, N, _ = points.shape
        
        # 输入嵌入
        embed_input = torch.cat([points, local_features], dim=-1)
        X = self.embed_linear(embed_input)
        
        # 构建语义KNN图
        if self.knn_builder.mode == 'mixed':
            knn_idx = self.knn_builder.build(None, self.k, points, local_features)
        else:
            knn_idx = self.knn_builder.build(X, self.k)
        
        # 获取邻居点信息
        neighbor_pts = self.index_points(points, knn_idx)
        neighbor_X = self.index_features(X, knn_idx)
        
        # 线性变换
        Q = self.W_Q(X)
        K = self.W_K(neighbor_X)
        V = self.W_V(neighbor_X)
        
        # 计算边偏差 from GAT
        center_pts = points.unsqueeze(2)
        rel_pos = neighbor_pts - center_pts
        edge_input = torch.cat([center_pts.expand_as(neighbor_pts), neighbor_pts, rel_pos], dim=-1)
        b_ij = self.edge_mlp(edge_input).squeeze(-1)
        
        # 注意力分数计算
        Q = Q.view(B, N, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        K = K.view(B, N, self.k, self.n_heads, self.d_k).permute(0, 3, 1, 2, 4)
        
        attn_scores = torch.matmul(
            Q.unsqueeze(3), 
            K.transpose(-1, -2)
        ).squeeze(3) / (self.d_k ** 0.5)
        
        attn_scores = attn_scores + b_ij.unsqueeze(1)
        
        # 应用注意力掩码
        mask = torch.zeros_like(attn_scores)
        mask = mask.scatter(3, knn_idx.unsqueeze(1), 1)
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # 归一化和聚合
        attn_weights = F.softmax(attn_scores, dim=-1)
        V = V.view(B, N, self.k, self.n_heads, self.d_k).permute(0, 3, 1, 4, 2)
        
        output = torch.matmul(
            attn_weights.unsqueeze(3), 
            V.transpose(-1, -2)
        ).squeeze(3)
        
        # 合并多头输出
        output = output.permute(0, 2, 1, 3).reshape(B, N, -1)
        global_features = self.out_linear(output)
        
        return global_features

    def index_points(self, points, idx):
        """高效索引邻居点"""
        B, N, C = points.shape
        k = idx.shape[-1]
        
        idx_base = torch.arange(B, device=points.device).view(-1, 1, 1) * N
        idx_flat = (idx + idx_base).view(-1)
        points_flat = points.reshape(B*N, C)
        return points_flat[idx_flat].view(B, N, k, C)
    
    def index_features(self, features, idx):
        """高效索引邻居特征"""
        B, N, C = features.shape
        k = idx.shape[-1]
        
        idx_base = torch.arange(B, device=features.device).view(-1, 1, 1) * N
        idx_flat = (idx + idx_base).view(-1)
        features_flat = features.reshape(B*N, C)
        return features_flat[idx_flat].view(B, N, k, C)


class GeometricEncoder(nn.Module):
    """
    完整几何感知编码器
    """
    def __init__(self, 
                 local_dim=256,
                 d_model=512,
                 k_gnn=16,
                 k_attn=16,
                 n_heads=8,
                 attn_knn_mode='cosine',
                 reduce_dim=8,
                 mixed_weights=(0.7, 0.3)):
        super().__init__()
        
        # GNN特征提取器 几何拓扑
        self.gnn_extractor = GNNFeatureExtractor(
            local_dim=local_dim,
            k_neighbors=k_gnn
        )
        
        # 图注意力Transformer 语义拓扑
        self.graph_attn_transformer = GraphAttentionTransformer(
            local_dim=local_dim,
            d_model=d_model,
            n_heads=n_heads,
            k_neighbors=k_attn,
            knn_mode=attn_knn_mode,
            reduce_dim=reduce_dim,
            mixed_weights=mixed_weights
        )

    def forward(self, points):
        # GNN局部特征提取
        local_features = self.gnn_extractor(points)
        
        # 图注意力Transformer编码
        global_features = self.graph_attn_transformer(local_features, points)
        
        return global_features

