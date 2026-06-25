import torch
import torch.nn as nn
import torch.nn.functional as F




class ViewAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        # Cross-View Attention 파라미터 (Q, K, V)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5
        
    def forward(self, h_list):
        stacked = torch.stack(h_list, dim=1) # (B, V, N, C)
        B, V, N, C = stacked.shape
        
        # 노드(N)별로 여러 뷰(V) 간의 어텐션을 수행하기 위해 (B*N, V, C) 형태로 변환
        stacked_flat = stacked.transpose(1, 2).reshape(B * N, V, C)
        
        # 각 노드가 가진 V개 뷰의 평균 상태(Context)를 Query로 사용
        q_mean = stacked_flat.mean(dim=1, keepdim=True) # (B*N, 1, C)
        
        Q = self.q_proj(q_mean) # (B*N, 1, C)
        K = self.k_proj(stacked_flat) # (B*N, V, C)
        V_val = self.v_proj(stacked_flat) # (B*N, V, C)
        
        # 어텐션 스코어 계산 및 Softmax 가중치 산출
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale # (B*N, 1, V)
        weights = F.softmax(attn_scores, dim=-1) # (B*N, 1, V)
        
        # 뷰 가중합 (Weighted Sum over Views)
        out_flat = torch.bmm(weights, V_val).squeeze(1) # (B*N, C)
        out = out_flat.reshape(B, N, C)
        
        # XAI 분석용 글로벌 뷰 가중치 계산
        weights_reshaped = weights.squeeze(1).reshape(B, N, V) # (B, N, V)
        global_view_weights = weights_reshaped.mean(dim=1) # (B, V)
        
        return out, global_view_weights


class NodeAttentionPooling(nn.Module):
    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.attention_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, num_heads)
        )
        self.proj = nn.Linear(hidden_dim * num_heads, hidden_dim)
        
    def forward(self, x):
        # x shape: (B, N, C)
        attn_scores = self.attention_net(x) # (B, N, Heads)
        node_weights = F.softmax(attn_scores, dim=1) # (B, N, Heads)
        
        # (B, Heads, N) @ (B, N, C) -> (B, Heads, C)
        graph_feat = torch.bmm(node_weights.transpose(1, 2), x) 
        
        # Flatten and project
        graph_feat = graph_feat.view(x.size(0), -1)
        graph_feat = self.proj(graph_feat)
        
        # Return 1st head's weights for compatibility with XAI script
        return graph_feat, node_weights[:, :, 0]


class NeuroGraphBlock(nn.Module):
    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        # 1D CNN(MultiScaleLocalMixer) 제거됨 - 아틀라스 노드의 위상 구조 파괴 방지
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin_pos_smooth = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_neg_smooth = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_pos_diff   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_neg_diff   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_pos_smooth_m = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_pos_diff_m   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.view_attention = ViewAttention(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), 
            nn.GELU(), 
            nn.Dropout(dropout), 
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.norm3 = nn.LayerNorm(hidden_dim)


    def forward(self, x, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m):
        # 1D CNN 통과 과정을 생략하고 바로 정규화(LayerNorm)만 수행
        x = self.norm1(x)
        residual = x


        h1 = torch.bmm(l_ps_g, self.lin_pos_smooth(x))
        h2 = torch.bmm(l_ns_g, self.lin_neg_smooth(x))
        h3 = torch.bmm(l_pd_g, self.lin_pos_diff(x))
        h4 = torch.bmm(l_nd_g, self.lin_neg_diff(x))
        h5 = torch.bmm(l_ps_m, self.lin_pos_smooth_m(x))
        h6 = torch.bmm(l_pd_m, self.lin_pos_diff_m(x))


        x_spatial, view_weights = self.view_attention([h1, h2, h3, h4, h5, h6])
        x = self.norm2(x_spatial + residual)


        residual = x
        x = self.norm3(self.mlp(x) + residual)
        return x, view_weights