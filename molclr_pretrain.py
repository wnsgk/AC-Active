import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool
from torch_geometric.utils import add_self_loops, degree

# MolCLR 스타일 GINConv (edge features 없이)
class GINConv(MessagePassing):
    def __init__(self, emb_dim):
        super(GINConv, self).__init__(aggr="add")
        
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.BatchNorm1d(2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim)
        )
        self.eps = nn.Parameter(torch.Tensor([0]))

    def forward(self, x, edge_index):
        out = self.propagate(edge_index, x=x)
        out = self.mlp((1 + self.eps) * x + out)
        return out

    def message(self, x_j):
        return x_j

    def update(self, aggr_out):
        return aggr_out


# MolCLR 스타일 GIN Encoder
class MolCLRGIN(nn.Module):
    """
    MolCLR 스타일의 GIN encoder
    - atom embedding 사용 (GraphMVP 스타일과 호환)
    - MolCLR pretrained weights 로드 가능
    """
    def __init__(self, args, num_layer=5, emb_dim=300, feat_dim=512, 
                 drop_ratio=0.0, pool='mean', 
                 num_atom_type=120, num_chirality_tag=3):
        super(MolCLRGIN, self).__init__()
        
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.drop_ratio = drop_ratio
        
        # Atom embeddings (GraphMVP 스타일)
        self.x_embedding1 = nn.Embedding(num_atom_type, emb_dim)
        self.x_embedding2 = nn.Embedding(num_chirality_tag, emb_dim)
        nn.init.xavier_uniform_(self.x_embedding1.weight.data)
        nn.init.xavier_uniform_(self.x_embedding2.weight.data)
        
        # GNN layers
        self.gnns = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for layer in range(num_layer):
            self.gnns.append(GINConv(emb_dim))
            self.batch_norms.append(nn.BatchNorm1d(emb_dim))
        
        # Pooling
        if pool == 'mean':
            self.pool = global_mean_pool
        elif pool == 'add':
            self.pool = global_add_pool
        else:
            raise ValueError(f"Invalid pooling: {pool}")
        
        # Projection head (MolCLR 스타일)
        self.proj_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(inplace=True),
            nn.Linear(emb_dim, feat_dim)
        )
    
    def forward(self, x, edge_index, edge_attr, batch):
        """
        x: [num_nodes, 2] - (atom_type, chirality)
        edge_index: [2, num_edges]
        edge_attr: [num_edges, 2] - (bond_type, direction) - 사용 안 함
        batch: [num_nodes]
        """
        # Atom embedding
        h = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        
        # GNN layers
        for layer in range(self.num_layer):
            h = self.gnns[layer](h, edge_index)
            h = self.batch_norms[layer](h)
            
            if layer != self.num_layer - 1:
                h = F.relu(h)
            h = F.dropout(h, p=self.drop_ratio, training=self.training)
        
        # Pooling
        h = self.pool(h, batch)
        
        return h
    
    def get_embeddings(self, x, edge_index, edge_attr, batch):
        """
        Projection head 없이 embedding만 반환 (downstream task용)
        """
        return self.forward(x, edge_index, edge_attr, batch)
    
    def get_projection(self, x, edge_index, edge_attr, batch):
        """
        Projection head까지 통과한 representation 반환
        """
        h = self.forward(x, edge_index, edge_attr, batch)
        return self.proj_head(h)


def load_molclr_weights(model, checkpoint_path, device='cpu', strict=False):
    """
    MolCLR pretrained weights를 로드
    
    Args:
        model: MolCLRGIN 모델
        checkpoint_path: MolCLR checkpoint 경로
        device: 'cpu' or 'cuda'
        strict: False면 호환되는 파라미터만 로드
    """
    print(f"Loading MolCLR weights from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # checkpoint 형식 처리
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # 'module.' prefix 제거
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    # 모델에 맞게 key mapping
    model_dict = model.state_dict()
    matched_dict = {}
    
    for k, v in new_state_dict.items():
        # atom embedding은 제외 (랜덤 초기화 유지)
        if 'x_embedding' in k:
            print(f"Skipping {k} (keeping random init for embeddings)")
            continue
            
        if k in model_dict and model_dict[k].shape == v.shape:
            matched_dict[k] = v
            print(f"✓ Loaded {k}: {v.shape}")
        else:
            print(f"✗ Skipped {k}: shape mismatch or not found")
    
    # 매칭된 weights 로드
    model_dict.update(matched_dict)
    model.load_state_dict(model_dict, strict=False)
    
    print(f"\n✓ Successfully loaded {len(matched_dict)}/{len(new_state_dict)} parameters")
    print(f"  - GNN layers: transferred")
    print(f"  - Atom embeddings: kept random init (fine-tune these)")
    
    return model
