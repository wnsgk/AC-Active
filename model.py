
import numpy as np
from copy import deepcopy
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch_geometric.nn import global_add_pool, global_mean_pool, BatchNorm, GCNConv, GINConv, MessagePassing
from torch_geometric.utils import add_self_loops
from captum.attr import IntegratedGradients
from model_pretrain import PretrainGIN, GINet
from transformers import AutoModel, AutoTokenizer

class Molformer(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model_name = "ibm/MoLFormer-XL-both-10pct"
        
        # 1. Pre-trained Molformer 및 Tokenizer 로드
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self.transformer = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)

        if not hasattr(self.transformer, 'warn_if_padding_and_no_attention_mask'):
            self.transformer.warn_if_padding_and_no_attention_mask = lambda *args, **kwargs: None
        # Molformer의 출력 차원은 보통 768입니다. 
        # GCN 코드의 흐름에 맞춰 hidden_dim으로 변환해주는 projection 레이어를 추가합니다.
        self.project_in = torch.nn.Linear(768, args.hidden_dim)

        # 2. GCN 클래스와 동일한 구조의 FC 레이어 (x_fc, x_bn)
        self.x_fc = torch.nn.ModuleList()
        self.x_bn = torch.nn.ModuleList()
        for _ in range(args.gcn_x_fc_layer):
            self.x_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.x_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        # 3. Output 레이어 (Task에 따른 분기 처리는 MLP 스타일 참고)
        if hasattr(args, 'task') and args.task == 'reg':
            self.out = torch.nn.Linear(args.hidden_dim, 1)
            self.task = 'regression'
        else:
            self.out = torch.nn.Linear(args.hidden_dim, args.output_dim)
            self.task = 'classification'

    def embed(self, graph):
        # graph.smiles는 리스트 형태 (Batch size만큼의 SMILES 문자열)
        smiles_list = graph.smiles
        
        # SMILES를 토큰화 및 텐서 변환 (GPU 이동 포함)
        inputs = self.tokenizer(smiles_list, return_tensors="pt", padding=True, truncation=True).to(self.transformer.device)

        # Transformer 통과
        outputs = self.transformer(
            input_ids=inputs['input_ids'], 
            attention_mask=inputs['attention_mask']
        )
        
        # [CLS] 토큰의 임베딩을 분자 전체의 표현형으로 사용 (GCN의 pooling 결과와 대응됨)
        # outputs.last_hidden_state: [Batch, Sequence_length, 768]
        x = outputs.last_hidden_state[:, 0, :] 
        
        # GCN의 hidden_dim으로 맞춤
        x = F.elu(self.project_in(x))

        # GCN과 동일한 FC 레이어 통과
        for fc, bn in zip(self.x_fc, self.x_bn):
            x = fc(x)
            x = bn(x)
            x = F.relu(x)
        
        return x
    
    def forward(self, graph, need_emb=True, return_feature=False):
        if need_emb:
            x = self.embed(graph)
        else:
            # 이미 임베딩된 텐서가 들어온 경우 (graph 자체가 텐서일 때)
            x = graph

        emb = x
        x = self.out(x)
        
        if self.task == 'regression':
            if return_feature:
                return x, emb
            return x
            
        x = F.log_softmax(x, dim=1)
        if return_feature:
            return x, emb
        return x
    
class MLP(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.fc = torch.nn.ModuleList()
        self.bn = torch.nn.ModuleList()
        for i in range(args.mlp_fc_layer):
            self.fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))
        if args.task == 'reg':
            self.out = torch.nn.Linear(args.hidden_dim, 1)
            self.task = 'regression'
        else:
            self.out = torch.nn.Linear(args.hidden_dim, args.output_dim)
            self.task = 'classification'

    def embed(self, fp):
        x = fp

        for fc, bn in zip(self.fc, self.bn):
            x = fc(x)
            x = bn(x)
            x = F.relu(x)

        return x

    def forward(self, fp, need_emb=True, return_feature=False):
        if need_emb:
            x = self.embed(fp)
        else:
            x = fp
        emb = x
        x = self.out(x)
        if self.task == 'regression':
            if return_feature:
                return x, emb
            return x
        x = F.log_softmax(x, 1)

        if return_feature:
            return x, emb
        return x
    






class GCN(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.atom_embedding = torch.nn.Linear(args.mol_emb_dim, args.hidden_dim)

        self.graph_conv = torch.nn.ModuleList()
        self.graph_bn = torch.nn.ModuleList()
        for _ in range(args.gcn_graph_conv_layer):
            self.graph_conv.append(GCNConv(args.hidden_dim, args.hidden_dim))
            self.graph_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        self.x_fc = torch.nn.ModuleList()
        self.x_bn = torch.nn.ModuleList()
        for i in range(args.gcn_x_fc_layer):
            self.x_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.x_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        self.out = torch.nn.Linear(args.hidden_dim, args.output_dim)

    def embed(self, graph):
        x, edge_index, batch = graph.x, graph.edge_index, graph.batch
        
        x = F.elu(self.atom_embedding(x))

        for conv, bn in zip(self.graph_conv, self.graph_bn):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)

        x = global_add_pool(x, batch)

        for fc, bn in zip(self.x_fc, self.x_bn):
            x = fc(x)
            x = bn(x)
            x = F.relu(x)
        
        return x
    
    def forward(self, graph, need_emb=True):
        if need_emb:
            x = self.embed(graph)
        else:
            x = graph

        x = self.out(x)
        x = F.log_softmax(x, 1)

        return x















class GINL(torch.nn.Module):
    def __init__(self, args, need_pretrain=False):
        super().__init__()

        self.need_pretrain = need_pretrain
        self.beta = 0.1

        self.atom_embedding = torch.nn.Linear(args.mol_emb_dim, args.hidden_dim)

        self.graph_conv = torch.nn.ModuleList()
        self.graph_bn = torch.nn.ModuleList()
        for _ in range(args.gin_graph_conv_layer):
            gin_mlp = torch.nn.Sequential(torch.nn.Linear(args.hidden_dim, args.hidden_dim),
                                          torch.nn.ReLU())
            self.graph_conv.append(GINConv(nn=gin_mlp))
            self.graph_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        self.x_fc = torch.nn.ModuleList()
        self.x_bn = torch.nn.ModuleList()
        for i in range(args.gin_x_fc_layer):
            self.x_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.x_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))
            
        self.fp_fc = torch.nn.ModuleList()
        self.fp_bn = torch.nn.ModuleList()
        for i in range(args.gin_fp_fc_layer):
            self.fp_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.fp_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        if args.task == 'reg':
            self.out = torch.nn.Linear(args.hidden_dim, 1)
            self.task = 'regression'
        else:
            self.out = torch.nn.Linear(args.hidden_dim, args.output_dim)
            self.task = 'classification'
            
        if need_pretrain:
            self.pretrain = PretrainGIN(args, emb_dim=300, layer_num=5)
            self.xp_fc = torch.nn.Linear(300, args.hidden_dim)

    def embed(self, graph):
        x, edge_index, xp, edgep_index, edgep_attr, batch, fp = graph.x, graph.edge_index, graph.xp, graph.edgep_index, graph.edgep_attr, graph.batch, graph.fp

        x = F.elu(self.atom_embedding(x))

        for conv, bn in zip(self.graph_conv, self.graph_bn):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            
        x = global_add_pool(x, batch)

        for fc, bn in zip(self.x_fc, self.x_bn):
            x = fc(x)
            x = bn(x)
            x = F.relu(x)

        for fc, bn in zip(self.fp_fc, self.fp_bn):
            fp = fc(fp)
            fp = bn(fp)
            fp = F.relu(fp)
        
        x = x + fp

        if self.need_pretrain:
            xp = self.pretrain(xp, edgep_index, edgep_attr, batch)
            xp = self.xp_fc(xp)

            x = x + self.beta * xp

        return x
    
    def forward(self, graph, need_emb=True, return_feature=False):
        if need_emb:
            x = self.embed(graph)
        else:
            x = graph

        emb = x

        x = self.out(x)
        if self.task == 'regression':
            if return_feature:
                return x, emb
            return x
        
        x = F.log_softmax(x, 1)

        if return_feature:
            return x, emb

        return x
















class GINE(torch.nn.Module):
    def __init__(self, args, need_pretrain=False):
        super().__init__()

        self.need_pretrain = need_pretrain
        self.beta = 0.1

        self.atom_embedding = torch.nn.Linear(args.mol_emb_dim, args.hidden_dim)

        self.graph_conv = torch.nn.ModuleList()
        self.graph_bn = torch.nn.ModuleList()
        for _ in range(args.gine_graph_conv_layer):
            gin_mlp = torch.nn.Sequential(torch.nn.Linear(args.hidden_dim, args.hidden_dim),   ###
                                          torch.nn.ReLU(),
                                          torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.graph_conv.append(GINConv(nn=gin_mlp))
            self.graph_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        self.x_fc = torch.nn.ModuleList()
        self.x_bn = torch.nn.ModuleList()
        for i in range(args.gine_x_fc_layer):   ###
            self.x_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.x_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))
            
        self.fp_fc = torch.nn.ModuleList()
        self.fp_bn = torch.nn.ModuleList()
        for i in range(args.gine_fp_fc_layer):
            self.fp_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.fp_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        if args.task == 'reg':
            self.out = torch.nn.Linear(args.hidden_dim, 1)
            self.task = 'regression'
        else:
            self.out = torch.nn.Linear(args.hidden_dim, args.output_dim)
            self.task = 'classification'

        if need_pretrain:
            self.pretrain = PretrainGIN(args, emb_dim=300, layer_num=5)
            self.xp_fc = torch.nn.Linear(300, args.hidden_dim)

    def embed(self, graph):
        x, edge_index, xp, edgep_index, edgep_attr, batch, fp = graph.x, graph.edge_index, graph.xp, graph.edgep_index, graph.edgep_attr, graph.batch, graph.fp

        x = F.elu(self.atom_embedding(x))

        for conv, bn in zip(self.graph_conv, self.graph_bn):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            
        x = global_add_pool(x, batch)

        for fc, bn in zip(self.x_fc, self.x_bn):
            x = fc(x)
            x = bn(x)
            x = F.relu(x)

        for fc, bn in zip(self.fp_fc, self.fp_bn):
            fp = fc(fp)
            #fp = bn(fp)   ###
            fp = F.relu(fp)
        
        x = x + fp

        if self.need_pretrain:
            xp = self.pretrain(xp, edgep_index, edgep_attr, batch)
            xp = self.xp_fc(xp)

            x = x + self.beta * xp

        return x
    
    def forward(self, graph, need_emb=True, return_feature=False):
        if need_emb:
            x = self.embed(graph)
        else:
            x = graph
        emb = x
        x = self.out(x)
        
        if self.task == 'regression':
            if return_feature:
                return x, emb
            return x
        
        x = F.log_softmax(x, 1)
        if return_feature:
            return x, emb
        return x
    






class GIND(torch.nn.Module):
    def __init__(self, args, need_pretrain=False):
        super().__init__()

        self.need_pretrain = need_pretrain
        self.beta = 0.1

        self.atom_embedding = torch.nn.Linear(args.mol_emb_dim, args.hidden_dim)

        self.graph_conv = torch.nn.ModuleList()
        self.graph_bn = torch.nn.ModuleList()
        for _ in range(args.gin_graph_conv_layer):
            gin_mlp = torch.nn.Sequential(torch.nn.Linear(args.hidden_dim, args.hidden_dim),
                                          torch.nn.ReLU())
            self.graph_conv.append(GINConv(nn=gin_mlp))
            self.graph_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        self.x_fc = torch.nn.ModuleList()
        self.x_bn = torch.nn.ModuleList()
        for i in range(args.gin_x_fc_layer):
            self.x_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.x_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))
            
        self.fp_fc = torch.nn.ModuleList()
        self.fp_bn = torch.nn.ModuleList()
        for i in range(args.gin_fp_fc_layer):
            self.fp_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.fp_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        self.out = torch.nn.Linear(args.hidden_dim, args.output_dim)

        if need_pretrain:
            self.xp_fc = torch.nn.Linear(128, args.hidden_dim)

    def embed(self, graph):
        x, edge_index, xp, batch, fp = graph.x, graph.edge_index, graph.xp, graph.batch, graph.fp

        x = F.elu(self.atom_embedding(x))

        for conv, bn in zip(self.graph_conv, self.graph_bn):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            
        x = global_add_pool(x, batch)

        for fc, bn in zip(self.x_fc, self.x_bn):
            x = fc(x)
            x = bn(x)
            x = F.relu(x)

        for fc, bn in zip(self.fp_fc, self.fp_bn):
            fp = fc(fp)
            fp = bn(fp)
            fp = F.relu(fp)
        
        x = x + fp

        if self.need_pretrain:
            xp = self.xp_fc(xp)

            x = x + self.beta * xp

        return x
    
    def forward(self, graph, need_emb=True):
        if need_emb:
            x = self.embed(graph)
        else:
            x = graph

        x = self.out(x)
        x = F.log_softmax(x, 1)

        return x

class PreGNN(torch.nn.Module):
    def __init__(self, args, need_pretrain=False):
        super().__init__()

        self.need_pretrain = need_pretrain
        self.beta = 0.1

        self.atom_embedding = torch.nn.Linear(args.mol_emb_dim, args.hidden_dim)

        self.graph_conv = torch.nn.ModuleList()
        self.graph_bn = torch.nn.ModuleList()
        for _ in range(args.gine_graph_conv_layer):
            gin_mlp = torch.nn.Sequential(torch.nn.Linear(args.hidden_dim, args.hidden_dim),   ###
                                          torch.nn.ReLU(),
                                          torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.graph_conv.append(GINConv(nn=gin_mlp))
            self.graph_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        self.x_fc = torch.nn.ModuleList()
        self.x_bn = torch.nn.ModuleList()
        for i in range(args.gine_x_fc_layer):   ###
            self.x_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.x_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))
            
        self.fp_fc = torch.nn.ModuleList()
        self.fp_bn = torch.nn.ModuleList()
        for i in range(args.gine_fp_fc_layer):
            self.fp_fc.append(torch.nn.Linear(args.hidden_dim, args.hidden_dim))
            self.fp_bn.append(BatchNorm(args.hidden_dim, allow_single_element=True))

        if args.task == 'reg':
            self.out = torch.nn.Linear(args.hidden_dim, 1)
            self.task = 'regression'
        else:
            self.out = torch.nn.Linear(args.hidden_dim, args.output_dim)
            self.task = 'classification'

        if need_pretrain:
            self.pretrain = PretrainGIN(args, emb_dim=300, layer_num=5)
            self.xp_fc = torch.nn.Linear(300, args.hidden_dim)

    def embed(self, graph):
        x, edge_index, xp, edgep_index, edgep_attr, batch, fp = graph.x, graph.edge_index, graph.xp, graph.edgep_index, graph.edgep_attr, graph.batch, graph.fp

        xp = self.pretrain(xp, edgep_index, edgep_attr, batch)
        xp = self.xp_fc(xp)

        return xp
    
    def forward(self, graph, need_emb=True, return_feature=False):
        if need_emb:
            x = self.embed(graph)
        else:
            x = graph
        emb = x
        x = self.out(x)
        
        if self.task == 'regression':
            if return_feature:
                return x, emb
            return x
        
        x = F.log_softmax(x, 1)
        if return_feature:
            return x, emb
        return x
    


class CliffPredictionModule(torch.nn.Module):
    def __init__(self, in_dims, hidden_dim=128):
        super().__init__()

        self.cliff_head = torch.nn.Sequential(
            torch.nn.Linear(in_dims, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1)  # loss scalar 출력
        )

    def forward(self, h):
        # h_i shape: [B, 1, embed_dim]
        h_i = h.unsqueeze(1)
        # h_j shape: [1, B, embed_dim]
        h_j = h.unsqueeze(0)
        abs_diff = torch.abs(h_i - h_j)
        
        # 3-2. AC 예측 헤드 통과
        # pred_cliff_logits shape: [B, B, 1] ---squeeze---> [B, B]
        pred_cliff_logits = self.cliff_head(abs_diff).squeeze(-1)
        
        # 학습 시에는 두 예측 결과를 모두 반환
        return pred_cliff_logits
    
    def forward(self, h1, h2):
        """
        두 개의 임베딩 셋 (h1, h2)을 입력받아
        그 '차이'에 대한 Cliff 예측값을 반환합니다.
        
        - 학습 시: h1=h(B,dim), h2=h(B,dim) -> [B, B] 반환
        - 평가 시: h1=H_U(B,dim), h2=H_L(L,dim) -> [B, L] 반환
        """
        
        # 2. 차이 벡터 계산 로직 (내장)
        # h1_i shape: [B, 1, embed_dim]
        # h2_j shape: [1, L, embed_dim] (L은 B와 같을 수 있음)
        h1_i = h1.unsqueeze(1)
        h2_j = h2.unsqueeze(0)
        
        # abs_diff shape: [B, L, embed_dim]
        abs_diff = torch.abs(h1_i - h2_j)
        
        # 3. MLP 헤드 통과
        # pred_cliff_logits shape: [B, L, 1] ---squeeze---> [B, L]
        pred_cliff_logits = self.cliff_head(abs_diff).squeeze(-1)
        
        return pred_cliff_logits
    def forward_pairs(self, h1, h2):
        """
        이미 선택된 pair들에 대해서만 계산
        
        Args:
            h1: (num_pairs, embed_dim) - 첫 번째 요소들
            h2: (num_pairs, embed_dim) - 두 번째 요소들
        
        Returns:
            pred_cliff_logits: (num_pairs,) - 각 pair의 예측값
        """
        # 이미 대응되는 pair끼리만 계산 (broadcasting 없음!)
        abs_diff = torch.abs(h1 - h2)  # (num_pairs, embed_dim)
        
        # MLP 통과
        pred_cliff_logits = self.cliff_head(abs_diff).squeeze(-1)  # (num_pairs,)
        
        return pred_cliff_logits

#####################################################



class Model(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        if args.architecture == 'mlp':
            self.model = MLP(args)
        elif args.architecture == 'gcn':
            self.model = GCN(args)

        elif args.architecture == 'ginl':
            self.model = GINL(args)
        elif args.architecture == 'ginlp':
            self.model = GINL(args, need_pretrain=True)
            self.model.pretrain.load_state_dict(torch.load(args.pretrain_file), strict=True)

        elif args.architecture == "gine":
            self.model = GINE(args)
        elif args.architecture == "ginep":
            self.model = GINE(args, need_pretrain=True)
            # if args.mode == "e":
            if args.mode == "a" or args.mode == "e":
                self.model.pretrain.load_state_dict(torch.load(args.pretrain_file), strict=True)
            elif args.mode == "a":
                self.model.load_state_dict(torch.load(args.pretrain_file), strict=True)
        
        elif args.architecture == "gind":
            self.model = GIND(args, need_pretrain=True)
        elif args.architecture == "pre":
            self.model = PreGNN(args, need_pretrain=True)
        elif args.architecture == "molformer":
            self.model = Molformer(args)


        self.device_type = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(self.device_type)
        if args.task == 'reg':
            self.loss_fn = torch.nn.MSELoss()
        else:
            self.loss_fn = torch.nn.NLLLoss()
        self.train_loss = []

        self.model = self.model.to(self.device)
        # self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scaler = torch.cuda.amp.GradScaler()

        if args.anchored:   # Save initial weights in the model for the anchored regularization and move them to the gpu
            self.model.anchor_weights = deepcopy({i: j for i, j in self.model.named_parameters()})
            self.model.anchor_weights = {i: j.to(self.device) for i, j in self.model.anchor_weights.items()}

        self.cliff_prediction_module = CliffPredictionModule(in_dims=args.hidden_dim, hidden_dim=128).to(self.device)
        self.architecture = args.architecture
        self.sim_threshold = 0.6
        self.optimizer = torch.optim.Adam([
            # 그룹 1: 메인 모델의 파라미터
            {'params': self.model.parameters(), 
            'lr': args.lr, 
            'weight_decay': args.weight_decay},
            
            # 그룹 2: Cliff 모듈의 파라미터
            {'params': self.cliff_prediction_module.parameters(), 
            'lr': args.lr,  # (우선 동일한 lr로 시작)
            'weight_decay': args.weight_decay}
        ])

    def train(self, dataloader):
        ig = IntegratedGradients(self.model)
        model_ref = deepcopy(self.model)

        for epoch_i in range(self.args.epochs):

            model_old = deepcopy(self.model)

            epoch_loss = 0
            epoch_item = 0

            for idx, batch in enumerate(dataloader):
                with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):

                    x, y = batch[0].to(self.device), batch[1].to(self.device)
                    y_hat = self.model(x)

                    if len(y_hat) == 0:
                        y_hat = y_hat.unsqueeze(0)
                    loss = self.loss_fn(y_hat, y.squeeze())

                    if self.args.anchored:   # Calculate the total anchored L2 loss
                        l2_loss = 0
                        for param_name, params in self.model.named_parameters():
                            anchored_param = self.model.anchor_weights[param_name]
                            l2_loss += (self.args.l2_lambda / len(y)) * torch.mul(params - anchored_param, params - anchored_param).sum()

                        loss = loss + l2_loss   # Add anchored loss to regular loss according to Pearce et al. (2018)
                    
                    if self.args.strategy == "grpo":
                        with torch.no_grad():
                            y_hat_ref = model_ref(x)
                            y_hat_old = model_old(x)
                            x_embed = self.model.embed(x)
                        attributions, _ = ig.attribute(x_embed, additional_forward_args=(False,), target=1, n_steps=20, method='gausslegendre', return_convergence_delta=True)

                        ratio = torch.mean(torch.exp(y_hat - y_hat_old), dim=1)

                        attributions = torch.norm(attributions, p=1, dim=1)
                        uncertainty = (attributions - torch.min(attributions)) / (torch.max(attributions) - torch.min(attributions))
                        uncertainty_ratio = torch.where((torch.squeeze(y) == 0) & (torch.exp(y_hat[:, 1]) > 0.5), 1-uncertainty, torch.ones_like(uncertainty))

                        adv = 1 - (torch.squeeze(y) - torch.exp(y_hat[:, 1]))**2 * uncertainty_ratio
                        adv = (adv - torch.min(adv)) / (torch.max(adv) - torch.min(adv))

                        kl = torch.mean(torch.exp(y_hat_ref - y_hat) - (y_hat_ref - y_hat) - 1, dim=1)

                        grpo_loss = -(torch.clamp(ratio, 1-self.args.grpo_epsilon, 1+self.args.grpo_epsilon) * adv - self.args.grpo_beta * kl) * self.args.grpo_lambda
                        grpo_loss = torch.mean(grpo_loss)
                        loss = loss + grpo_loss

                        
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    epoch_loss += loss.item()
                    epoch_item += 1

            self.train_loss.append(epoch_loss / epoch_item)



    def calculate_fp_similarity_matrix(self, fp_batch_U, fp_batch_L):
        """
        (평가/AL용) Unlabeled 배치 [B, dim]와 Labeled 셋 [L, dim]를 입력받아,
        '두 셋 간의' Tanimoto 유사도 행렬 [B, L]를 반환합니다.
        """
        fp_U_float = fp_batch_U.float() # [B, dim]
        fp_L_float = fp_batch_L.float() # [L, dim]
        
        # [B, dim] @ [dim, L] -> [B, L]
        inter = torch.matmul(fp_U_float, fp_L_float.t())
        
        sums_U = fp_U_float.sum(dim=1).unsqueeze(1) # [B, 1]
        sums_L = fp_L_float.sum(dim=1).unsqueeze(0) # [1, L]
        
        # [B, L]
        union = sums_U + sums_L - inter
        
        eps = 1e-6
        sim_matrix = inter / (union + eps)
        
        return sim_matrix

    def train_cliff(self, dataloader):
        ig = IntegratedGradients(self.model)
        model_ref = deepcopy(self.model)
        self.model.train()
        self.cliff_prediction_module.train()

        for epoch_i in range(self.args.epochs):

            model_old = deepcopy(self.model)

            epoch_loss = 0
            epoch_item = 0

            for idx, batch in enumerate(dataloader):
                with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):

                    x, y = batch[0].to(self.device), batch[1].to(self.device)
                    y_hat, embeddings = self.model(x, return_feature=True)

                    if len(y_hat) == 0:
                        y_hat = y_hat.unsqueeze(0)
                    loss = self.loss_fn(y_hat, y.squeeze())

                    if self.args.anchored:   # Calculate the total anchored L2 loss
                        l2_loss = 0
                        for param_name, params in self.model.named_parameters():
                            anchored_param = self.model.anchor_weights[param_name]
                            l2_loss += (self.args.l2_lambda / len(y)) * torch.mul(params - anchored_param, params - anchored_param).sum()

                        loss = loss + l2_loss   # Add anchored loss to regular loss according to Pearce et al. (2018)
                    
                    if self.args.strategy == "grpo":
                        with torch.no_grad():
                            y_hat_ref = model_ref(x)
                            y_hat_old = model_old(x)
                            x_embed = self.model.embed(x)
                        attributions, _ = ig.attribute(x_embed, additional_forward_args=(False,), target=1, n_steps=20, method='gausslegendre', return_convergence_delta=True)

                        ratio = torch.mean(torch.exp(y_hat - y_hat_old), dim=1)

                        attributions = torch.norm(attributions, p=1, dim=1)
                        uncertainty = (attributions - torch.min(attributions)) / (torch.max(attributions) - torch.min(attributions))
                        uncertainty_ratio = torch.where((torch.squeeze(y) == 0) & (torch.exp(y_hat[:, 1]) > 0.5), 1-uncertainty, torch.ones_like(uncertainty))

                        adv = 1 - (torch.squeeze(y) - torch.exp(y_hat[:, 1]))**2 * uncertainty_ratio
                        adv = (adv - torch.min(adv)) / (torch.max(adv) - torch.min(adv))

                        kl = torch.mean(torch.exp(y_hat_ref - y_hat) - (y_hat_ref - y_hat) - 1, dim=1)

                        grpo_loss = -(torch.clamp(ratio, 1-self.args.grpo_epsilon, 1+self.args.grpo_epsilon) * adv - self.args.grpo_beta * kl) * self.args.grpo_lambda
                        grpo_loss = torch.mean(grpo_loss)
                        loss = loss + grpo_loss
                    elif self.args.strategy == 'cliff':
                        if self.args.architecture == 'mlp':
                            true_sim = self.calculate_fp_similarity_matrix(x, x)
                        else:
                            true_sim = self.calculate_fp_similarity_matrix(x.fp, x.fp)
                        true_activity = y.view(-1, 1)
                        true_act_i = true_activity.unsqueeze(1)
                        true_act_j = true_activity.unsqueeze(0)
                        true_delta_act = torch.abs(true_act_i - true_act_j)
                        true_delta_act = true_delta_act.squeeze(-1)

                        CLIFF_ACT_THRESHOLD = 1.0

                        true_cliff_labels = (true_sim > self.sim_threshold) & \
                                            (true_delta_act >= CLIFF_ACT_THRESHOLD)
                        true_cliff_labels = true_cliff_labels.float()

                        mask = (true_sim > self.sim_threshold)

                        if mask.sum() == 0:
                            loss_cliff = torch.tensor(0.0).to(self.device)
                        else:
                            # 개선: 필요한 pair만 추출
                            i_indices, j_indices = torch.nonzero(mask, as_tuple=True)
                            
                            # 필요한 embedding만 선택
                            emb_i = embeddings[i_indices]  # (num_pairs, embed_dim)
                            emb_j = embeddings[j_indices]  # (num_pairs, embed_dim)
                            
                            # forward_pairs로 필요한 것만 계산
                            y_hat_masked = self.cliff_prediction_module.forward_pairs(emb_i, emb_j)
                            
                            # 정답 레이블도 필요한 것만 추출
                            labels_masked = true_cliff_labels[mask]
                            
                            num_positives = labels_masked.sum()
                            
                            if num_positives == 0:
                                criterion_cliff = torch.nn.BCEWithLogitsLoss()
                            else:
                                num_negatives = labels_masked.numel() - num_positives
                                pos_weight_value = num_negatives / num_positives
                                
                                criterion_cliff = torch.nn.BCEWithLogitsLoss(
                                    pos_weight=pos_weight_value.to(self.device)
                                )

                            loss_cliff = criterion_cliff(y_hat_masked, labels_masked)
                        lamda = 0.01

                        if len(y_hat) == 0:
                            y_hat = y_hat.unsqueeze(0)
                        loss = loss + lamda*loss_cliff


                        
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    epoch_loss += loss.item()
                    epoch_item += 1

            self.train_loss.append(epoch_loss / epoch_item)

    def train_cliff_reg(self, dataloader):
        ig = IntegratedGradients(self.model)
        model_ref = deepcopy(self.model)
        self.model.train()
        self.cliff_prediction_module.train()

        for epoch_i in range(self.args.epochs):

            model_old = deepcopy(self.model)

            epoch_loss = 0
            epoch_item = 0

            for idx, batch in enumerate(dataloader):
                with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):

                    x, y = batch[0].to(self.device), batch[1].to(self.device)
                    y_hat, embeddings = self.model(x, return_feature=True)

                    if len(y_hat) == 0:
                        y_hat = y_hat.unsqueeze(0)
                    loss = self.loss_fn(y_hat.squeeze(), y.squeeze())

                    if self.args.anchored:   # Calculate the total anchored L2 loss
                        l2_loss = 0
                        for param_name, params in self.model.named_parameters():
                            anchored_param = self.model.anchor_weights[param_name]
                            l2_loss += (self.args.l2_lambda / len(y)) * torch.mul(params - anchored_param, params - anchored_param).sum()

                        loss = loss + l2_loss   # Add anchored loss to regular loss according to Pearce et al. (2018)
                    
                    if self.args.strategy == "grpo":
                        with torch.no_grad():
                            y_hat_ref = model_ref(x)
                            y_hat_old = model_old(x)
                            x_embed = self.model.embed(x)
                        attributions, _ = ig.attribute(x_embed, additional_forward_args=(False,), target=1, n_steps=20, method='gausslegendre', return_convergence_delta=True)

                        ratio = torch.mean(torch.exp(y_hat - y_hat_old), dim=1)

                        attributions = torch.norm(attributions, p=1, dim=1)
                        uncertainty = (attributions - torch.min(attributions)) / (torch.max(attributions) - torch.min(attributions))
                        uncertainty_ratio = torch.where((torch.squeeze(y) == 0) & (torch.exp(y_hat[:, 1]) > 0.5), 1-uncertainty, torch.ones_like(uncertainty))

                        adv = 1 - (torch.squeeze(y) - torch.exp(y_hat[:, 1]))**2 * uncertainty_ratio
                        adv = (adv - torch.min(adv)) / (torch.max(adv) - torch.min(adv))

                        kl = torch.mean(torch.exp(y_hat_ref - y_hat) - (y_hat_ref - y_hat) - 1, dim=1)

                        grpo_loss = -(torch.clamp(ratio, 1-self.args.grpo_epsilon, 1+self.args.grpo_epsilon) * adv - self.args.grpo_beta * kl) * self.args.grpo_lambda
                        grpo_loss = torch.mean(grpo_loss)
                        loss = loss + grpo_loss
                    elif self.args.strategy == 'cliff':
                        if self.args.architecture == 'mlp':
                            true_sim = self.calculate_fp_similarity_matrix(x, x)
                        else:
                            true_sim = self.calculate_fp_similarity_matrix(x.fp, x.fp)
                        true_activity = y.view(-1, 1)
                        true_act_i = true_activity.unsqueeze(1)
                        true_act_j = true_activity.unsqueeze(0)
                        true_delta_act = torch.abs(true_act_i - true_act_j)
                        true_delta_act = true_delta_act.squeeze(-1)

                        CLIFF_ACT_THRESHOLD = 1.0

                        true_cliff_labels = (true_sim > self.sim_threshold) & \
                                            (true_delta_act >= CLIFF_ACT_THRESHOLD)
                        true_cliff_labels = true_cliff_labels.float()

                        mask = (true_sim > self.sim_threshold)

                        if mask.sum() == 0:
                            loss_cliff = torch.tensor(0.0).to(self.device)
                        else:
                            # 개선: 필요한 pair만 추출
                            i_indices, j_indices = torch.nonzero(mask, as_tuple=True)
                            
                            # 필요한 embedding만 선택
                            emb_i = embeddings[i_indices]  # (num_pairs, embed_dim)
                            emb_j = embeddings[j_indices]  # (num_pairs, embed_dim)
                            
                            # forward_pairs로 필요한 것만 계산
                            y_hat_masked = self.cliff_prediction_module.forward_pairs(emb_i, emb_j)
                            
                            # 정답 레이블도 필요한 것만 추출
                            labels_masked = true_cliff_labels[mask]
                            
                            num_positives = labels_masked.sum()
                            
                            if num_positives == 0:
                                criterion_cliff = torch.nn.BCEWithLogitsLoss()
                            else:
                                num_negatives = labels_masked.numel() - num_positives
                                pos_weight_value = num_negatives / num_positives
                                
                                criterion_cliff = torch.nn.BCEWithLogitsLoss(
                                    pos_weight=pos_weight_value.to(self.device)
                                )

                            loss_cliff = criterion_cliff(y_hat_masked, labels_masked)
                        lamda = 0.01

                        if len(y_hat) == 0:
                            y_hat = y_hat.unsqueeze(0)
                        loss = loss + lamda*loss_cliff


                        
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    epoch_loss += loss.item()
                    epoch_item += 1

            self.train_loss.append(epoch_loss / epoch_item)

    def predict(self, dataloader):
        y_hats = torch.tensor([])

        with torch.no_grad():
            with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
                for batch in dataloader:

                    x = batch[0].to(self.device)
                    y_hat = self.model(x)

                    if len(y_hat) == 0:
                        y_hat = y_hat.unsqueeze(0)
                    y_hats = torch.cat((y_hats, y_hat.cpu()), 0)

        return y_hats

    def predict_cliff(self, dataloader, train_dataloader):
        y_hats = torch.tensor([]).to(self.device)
        
        train_fp_list = []
        train_embeddings_list = []
        train_y_true_list = []
        self.model.eval()
        self.cliff_prediction_module.eval()
        all_final_scores = []
        
        with torch.no_grad():
            with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
                # Train set의 fingerprint, embedding, label 수집
                for batch in train_dataloader:
                    *xs, y = [t.to(self.device) for t in batch]
                    y_hat, embeddings = self.model(*xs, return_feature=True)
                    
                    if self.args.architecture == 'mlp':
                        train_fp_list.append(xs[0])
                    else:
                        train_fp_list.append(xs[0].fp)
                    train_embeddings_list.append(embeddings)
                    train_y_true_list.append(y.squeeze())
                
                train_fp = torch.cat(train_fp_list, dim=0).to(self.device)
                train_embeddings = torch.cat(train_embeddings_list, dim=0).to(self.device)
                train_y_true = torch.cat(train_y_true_list, dim=0).to(self.device)
                
                # Inference on test/unlabeled data
                for batch in dataloader:
                    if self.architecture in ['gcn', 'gat', 'gin']:
                        batch.to(self.device)
                        if hasattr(batch, "fp"):
                            y_hat = self.model(batch.x.float(), batch.edge_index, batch.batch, batch.fp)
                        else:
                            y_hat = self.model(batch.x.float(), batch.edge_index, batch.batch)
                    else:
                        *xs, y = [t.to(self.device) for t in batch]
                        y_hat, embeddings = self.model(*xs, return_feature=True)
                        
                        # ✅ Similarity matrix 먼저 계산
                        if self.args.architecture == 'mlp':
                            sim_matrix = self.calculate_fp_similarity_matrix(xs[0], train_fp)
                        else:
                            sim_matrix = self.calculate_fp_similarity_matrix(xs[0].fp, train_fp)
                        mask = (sim_matrix > self.sim_threshold)  # (batch_size, train_size)
                        
                        # 유사한 pair가 하나도 없는 경우 처리
                        if mask.sum() == 0:
                            # 모든 샘플에 대해 0.0 점수 할당
                            final_scores_batch = torch.zeros(embeddings.shape[0]).to(self.device)
                        else:
                            # ✅ 필요한 pair만 추출
                            i_indices, j_indices = torch.nonzero(mask, as_tuple=True)
                            
                            # 필요한 embedding만 선택
                            emb_i = embeddings[i_indices]  # (num_pairs, embed_dim)
                            emb_j = train_embeddings[j_indices]  # (num_pairs, embed_dim)
                            
                            # forward_pairs로 필요한 것만 계산
                            y_hat_cliff_pairs = self.cliff_prediction_module.forward_pairs(emb_i, emb_j)
                            cliff_probs_pairs = torch.sigmoid(y_hat_cliff_pairs)  # (num_pairs,)
                            
                            # train_y_true도 필요한 것만 선택
                            train_y_true_pairs = train_y_true[j_indices]  # (num_pairs,)
                            
                            # Conditional scores 계산 (필요한 pair만)
                            conditional_scores_pairs = torch.where(
                                train_y_true_pairs == 1,
                                1.0 - cliff_probs_pairs,
                                cliff_probs_pairs
                            )
                            
                            # ✅ Sparse matrix로 다시 재구성
                            batch_size = embeddings.shape[0]
                            train_size = train_embeddings.shape[0]
                            
                            # 전체 크기의 sparse tensor 생성 (메모리 효율적)
                            conditional_scores_full = torch.full(
                                (batch_size, train_size), 
                                float('nan'),
                                device=self.device,
                                dtype=torch.bfloat16  # ✅ 명시적으로 지정
                            )
                            conditional_scores_full[i_indices, j_indices] = conditional_scores_pairs
                            
                            # Max 또는 Mean aggregation
                            mx = False
                            if mx:
                                # Max 방식
                                conditional_scores_full[~mask] = -float('inf')
                                final_scores_batch, _ = torch.max(conditional_scores_full, dim=1)
                                final_scores_batch[torch.isinf(final_scores_batch)] = 0.0
                            else:
                                # Mean 방식 (masked)
                                final_scores_batch = torch.nanmean(conditional_scores_full, dim=1)
                                final_scores_batch = torch.nan_to_num(final_scores_batch, nan=0.0)
                        
                        all_final_scores.append(final_scores_batch)
                    
                    if len(y_hat) == 0:
                        y_hat = y_hat.unsqueeze(0)
                    y_hats = torch.cat((y_hats, y_hat), 0)
                
                final_scores_tensor = torch.cat(all_final_scores, dim=0)
        
        return y_hats, final_scores_tensor

    def predict_cliff2(self, dataloader, train_dataloader):
        y_hats = torch.tensor([]).to(self.device)
        
        train_fp_list = []
        train_embeddings_list = []
        train_y_true_list = []
        self.model.eval()
        self.cliff_prediction_module.eval()
        all_final_scores = []
        
        with torch.no_grad():
            with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
                for batch in train_dataloader:
                    *xs, y = [t.to(self.device) for t in batch]
                    y_hat, embeddings = self.model(*xs, return_feature = True)

                    # xs[0]가 핑거프린트 배치(예: [B, 2048])라고 가정
                    train_fp_list.append(xs[0])
                    # embeddings 배치(예: [B, 512])
                    train_embeddings_list.append(embeddings)
                    train_y_true_list.append(y.squeeze())
                train_fp = torch.cat(train_fp_list, dim=0).to(self.device)
                train_embeddings = torch.cat(train_embeddings_list, dim=0).to(self.device)
                train_y_true = torch.cat(train_y_true_list, dim=0).to(self.device)
                
                for batch in dataloader:
                    if self.architecture in ['gcn', 'gat', 'gin']:
                        batch.to(self.device)
                        if hasattr(batch, "fp"):
                            y_hat = self.model(batch.x.float(), batch.edge_index, batch.batch, batch.fp)
                        else:
                            y_hat = self.model(batch.x.float(), batch.edge_index, batch.batch)
                    else:
                        *xs, y = [t.to(self.device) for t in batch]
                        y_hat, embeddings = self.model(*xs, return_feature = True)
                        y_hat_cliff = self.cliff_prediction_module(embeddings, train_embeddings)
                        cliff_probs = torch.sigmoid(y_hat_cliff)

                        sim_matrix = self.calculate_fp_similarity_matrix(xs[0], train_fp)
                        mask = (sim_matrix > self.sim_threshold)

                        train_y_true_broadcast = train_y_true.unsqueeze(0)

                        conditional_scores = torch.where(
                            train_y_true_broadcast == 1,  # Labeled Set Y_TRUE가 1이면
                            1.0 - cliff_probs,          # 1 - score (Smooth 원함)
                            cliff_probs                 # Labeled Set Y_TRUE가 0이면
                        )                               # score (Cliff 원함)
                        # if cycle == 2:
                        #     conditional_scores = conditional_scores - 0.5
                        mx = False
                        if mx:
                            # 8. 마스킹 적용 (유사하지 않은 쌍은 무시)
                            conditional_scores[~mask] = -float('inf')

                            # 각 Unlabeled 분자(B)에 대해 가장 큰 점수를 선택
                            final_scores_batch, _ = torch.max(conditional_scores, dim=1) # dim=1 (L 차원)
                        else:
                            masked_scores = conditional_scores.masked_fill(~mask, float('nan'))
                            final_scores_batch = torch.nanmean(masked_scores, dim=1)
                            final_scores_batch = torch.nan_to_num(final_scores_batch, nan=-float('inf'))
                        
                        # (유사한 Labeled 샘플이 하나도 없어서 -inf가 된 경우 0으로 처리)
                        final_scores_batch[torch.isinf(final_scores_batch)] = 0.0
                        all_final_scores.append(final_scores_batch)

                    if len(y_hat) == 0:
                        y_hat = y_hat.unsqueeze(0)
                    y_hats = torch.cat((y_hats, y_hat), 0)
                final_scores_tensor = torch.cat(all_final_scores, dim=0)
                
        return y_hats, final_scores_tensor














class Ensemble(torch.nn.Module):
    def __init__(self, args):
        seeds = np.random.randint(0, 1000, (args.ensemble_size))
        self.args = args
        self.models = {i: Model(args) for i, s in enumerate(seeds)}

    def train(self, dataloader):
        for i, m in self.models.items():
            if self.args.strategy == "cliff":
                if self.args.task == 'reg':
                    m.train_cliff_reg(dataloader)
                else:
                    m.train_cliff(dataloader)
            else:
                m.train(dataloader)

    def predict(self, dataloader):
        logits_N_K_C = torch.stack([m.predict(dataloader) for m in self.models.values()], dim=1)

        return logits_N_K_C   # [N, ensemble_num, class_num]

    def predict_cliff(self, dataloader, train_dataloader):
        results_list = []
        for m in self.models.values():
            # result_tuple = (y_hats_model_i, scores_model_i)
            result_tuple = m.predict_cliff(dataloader, train_dataloader)
            results_list.append(result_tuple)

        y_hats_list, scores_list = zip(*results_list)

        ensemble_y_hats = torch.stack(y_hats_list, dim=1)
        ensemble_scores = torch.stack(scores_list, dim=1)

        return ensemble_y_hats, ensemble_scores
    
    def __getitem__(self, item):
        return self.models[item]

