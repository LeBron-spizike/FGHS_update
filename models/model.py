
import time
import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy
import torch.nn.functional as F
from .base_encoder import GNN_Encoder
from .relation import TaskRelationNet

# modify-seq-view: stable Transformer block, avoid torch._transformer_encoder_layer_fwd
class StableTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, dropout=0.1):
        super(StableTransformerBlock, self).__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, key_padding_mask=None):
        # x: [B, L, D]
        # modify-fix-double-backward
        # need_weights=True forces nn.MultiheadAttention to use the explicit math
        # implementation (baddbmm + softmax) instead of the fused
        # _scaled_dot_product_efficient_attention kernel. The fused kernel has no
        # double-backward, which MAML's second-order meta-gradient (create_graph=True)
        # requires -> "derivative for aten::_scaled_dot_product_efficient_attention_backward
        # is not implemented". The returned attention weights are unused here.
        attn_out, _ = self.attn(
            x, x, x,
            key_padding_mask=key_padding_mask,
            need_weights=True
        )
        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


# modify-seq-view: SMILES sequence encoder
class SMILESTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, seq_emb_dim, out_dim,
                 num_layers=1, num_heads=4, ffn_dim=256,
                 dropout=0.1, max_len=128):
        super(SMILESTransformerEncoder, self).__init__()

        self.max_len = max_len
        self.vocab_size = vocab_size

        self.token_emb = nn.Embedding(vocab_size, seq_emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, seq_emb_dim)

        self.layers = nn.ModuleList([
            StableTransformerBlock(
                dim=seq_emb_dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        self.proj = nn.Sequential(
            nn.Linear(seq_emb_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim)
        )

    def forward(self, input_ids, attention_mask):
        # input_ids may be [B, L] or [B * L]
        if input_ids.dim() == 1:
            input_ids = input_ids.view(-1, self.max_len)
        if attention_mask.dim() == 1:
            attention_mask = attention_mask.view(-1, self.max_len)

        input_ids = input_ids.long()
        attention_mask = attention_mask.long()

        # truncate if necessary
        if input_ids.size(1) > self.max_len:
            input_ids = input_ids[:, :self.max_len]
            attention_mask = attention_mask[:, :self.max_len]

        # avoid all-padding sequence
        empty_seq = attention_mask.sum(dim=1) == 0
        if empty_seq.any():
            attention_mask[empty_seq, 0] = 1
            input_ids[empty_seq, 0] = 1

        # hard clamp to avoid embedding index error
        input_ids = input_ids.clamp(min=0, max=self.vocab_size - 1)

        B, L = input_ids.size()
        device = input_ids.device

        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)

        x = self.token_emb(input_ids) + self.pos_emb(pos)

        key_padding_mask = attention_mask.eq(0)

        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        mask = attention_mask.unsqueeze(-1).float()
        h = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        z_seq = self.proj(h)
        return z_seq

# modify-seq-view
class TriViewFusion(nn.Module):
    """三视图门控融合。

    modify-gate-balance：在原始 softmax 门控之上Added三项可选的防坍塌机制，
    默认全部关闭（权重为 0 / 温度为 1），完全兼容旧行为：

    * 温度 softmax：logits / temperature，>1 让 alpha 更平滑，缓解饱和；
    * 视图丢弃：训练期以 gate_view_drop 概率屏蔽某一视图的 logit（推理/采集时不启用），
      迫使弱视图也获得梯度，打破 winner-take-all；
    * 熵奖励 + batch 层均衡：把 gate_entropy / gate_balance 暴露成属性，
      由 meta_learner.train_step 按 warmup 调度加入总损失。
      只约束 batch 平均使用率，不破坏逐样本自适应。
    """

    def __init__(self, emb_dim, dropout=0.1, args=None):
        super(TriViewFusion, self).__init__()

        self.args = args

        self.gate = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, 3)
        )

        self.out = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim)
        )

        # 供 train_step 读取的正则量（每次 forward 覆盖，需保留计算图）
        self.gate_entropy = None
        self.gate_balance = None

    def gate_regularization(self):
        """返回本次 forward 累积的门控正则项（标量，带梯度）；关闭时返回 0。"""
        a = self.args
        reg = None
        warmup = getattr(a, '_gate_warmup', 1.0)

        if (a is not None and getattr(a, 'gate_entropy_w', 0.0) > 0
                and self.gate_entropy is not None):
            term = -float(a.gate_entropy_w) * self.gate_entropy * warmup
            reg = term if reg is None else reg + term

        if (a is not None and getattr(a, 'gate_balance_w', 0.0) > 0
                and self.gate_balance is not None):
            term = float(a.gate_balance_w) * self.gate_balance * warmup
            reg = term if reg is None else reg + term

        if reg is None:
            # 无正则时给出零张量，保持与 loss 的dtype/device一致且不携带梯度
            return torch.zeros((), device=self.gate[0].weight.device)
        return reg

    def forward(self, z_struct, z_element, z_seq):
        """
        z_struct:  [B, D]
        z_element: [B, D]
        z_seq:     [B, D]
        """
        z_cat = torch.cat([z_struct, z_element, z_seq], dim=-1)
        logits = self.gate(z_cat)
        a = self.args

        temp = float(getattr(a, 'gate_temperature', 1.0) or 1.0) if a is not None else 1.0
        temp = max(temp, 1e-3)

        drop_p = float(getattr(a, 'gate_view_drop', 0.0) or 0.0) if a is not None else 0.0
        if self.training and drop_p > 0.0:
            # 整个 batch 随机丢弃一个视图（modality dropout）；
            # 推理/采集阶段 model.eval()，此处不触发，保证采集到的 alpha 真实。
            if torch.rand((), device=logits.device).item() < drop_p:
                dropped = torch.randint(0, 3, (1,), device=logits.device).item()
                mask = torch.ones_like(logits)
                mask[:, dropped] = 0.0
                logits = logits * mask - (1.0 - mask) * 1e9

        alpha = torch.softmax(logits / temp, dim=-1)

        # modify-gate-floor: 给每个视图的权重设下限，避免 softmax 饱和后某视图恒为 0
        # （此时熵正则对该视图的梯度也为 0，正则救不回来）。floor<1/3，加权后仍和为 1。
        floor = float(getattr(a, 'gate_alpha_floor', 0.0) or 0.0) if a is not None else 0.0
        if floor > 0.0:
            floor = min(floor, 0.30)
            alpha = (1.0 - 3.0 * floor) * alpha + floor

        # 正则量始终在 alpha 上计算并保存，是否计入 loss 由 train_step 的权重决定
        eps = 1e-8
        self.gate_entropy = -(alpha * (alpha + eps).log()).sum(dim=-1).mean()
        mean_alpha = alpha.mean(dim=0)                       # [3] batch 平均使用率
        self.gate_balance = ((mean_alpha - 1.0 / 3.0) ** 2).sum()

        z = (
            alpha[:, 0:1] * z_struct +
            alpha[:, 1:2] * z_element +
            alpha[:, 2:3] * z_seq
        )

        z = self.out(z)
        return z, alpha

class GCN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(GCN, self).__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, A, X):
        A_norm = A - 1e9 * torch.less_equal(A, 0.8)
        A_norm = A_norm.softmax(-1)

        return F.leaky_relu(A_norm.mm(self.fc(X)))


class KRGTS(nn.Module):
    def __init__(self, args, task_num, train_task_num, device):
        super(KRGTS, self).__init__()
        self.args = args
        self.device = device
        self.mol_encoder = GNN_Encoder(num_layer=args.mol_num_layer,
                                       emb_dim=args.emb_dim,
                                       JK=args.JK,
                                       drop_ratio=args.mol_dropout,
                                       graph_pooling=args.mol_graph_pooling,
                                       gnn_type=args.mol_gnn_type,
                                       batch_norm=args.mol_batch_norm,
                                       load_path=args.mol_pretrain_load_path).to(device)
        #modify-element
        in_dim = args.emb_dim
        
        self.relation_net = TaskRelationNet(args, in_dim=in_dim,
                                            num_layer=args.rel_layer,
                                            total_tasks=task_num,
                                            train_tasks=train_task_num,
                                            top_k=args.rel_top_k,
                                            dropout=args.rel_dropout,
                                            pre_dropout=args.rel_pre_dropout,
                                            device=device, num_relation_attr=args.num_relation_attr)
        

        # modify-seq-view: sequence encoder
        self.seq_encoder = SMILESTransformerEncoder(
            vocab_size=args.seq_vocab_size,
            seq_emb_dim=args.seq_emb_dim,
            out_dim=args.emb_dim,
            num_layers=args.seq_num_layers,
            num_heads=args.seq_num_heads,
            ffn_dim=args.seq_ffn_dim,
            dropout=args.seq_dropout,
            max_len=args.seq_max_len
        ).to(device)

        # modify-seq-view: tri-view adaptive fusion
        # modify-gate-balance: 传入 args 以启用可选的门控防坍塌机制
        self.tri_view_fusion = TriViewFusion(
            emb_dim=args.emb_dim,
            dropout=args.fusion_dropout,
            args=args
        ).to(device)

        #modify-element*                                    
        self.shared_fusion_fc = nn.Linear(args.emb_dim * 2, args.emb_dim).to(device)
        
        # modify-tri-view-align
        self.struct_proj = nn.Sequential(
            nn.Linear(args.emb_dim, args.view_proj_dim),
            nn.ReLU(),
            nn.Linear(args.view_proj_dim, args.view_proj_dim)
        ).to(device)
        
        self.element_proj = nn.Sequential(
            nn.Linear(args.emb_dim, args.view_proj_dim),
            nn.ReLU(),
            nn.Linear(args.view_proj_dim, args.view_proj_dim)
        ).to(device)
        
        self.seq_proj = nn.Sequential(
            nn.Linear(args.emb_dim, args.view_proj_dim),
            nn.ReLU(),
            nn.Linear(args.view_proj_dim, args.view_proj_dim)
        ).to(device)

        


    # def encode_mol(self, data):
    #     #modify-element
    #     z_struct = self.mol_encoder(data.x, data.edge_index, data.edge_attr, data.batch)
    #     if hasattr(data, "x_element"):
    #         z_element = self.mol_encoder(data.x_element, data.edge_index_element, data.edge_attr_element, data.batch_element)
    #         z_fused = torch.cat([z_struct, z_element], dim=-1)
    #         z_mol = self.shared_fusion_fc(z_fused) 
    #     else:
    #         z_mol = z_struct
    #     return z_mol
    #     #return self.mol_encoder(data.x, data.edge_index, data.edge_attr, data.batch)
    """
    def encode_mol(self, data):
        # =========================
        # 1. Enhanced structural view
        # =========================
        z_struct = self.mol_encoder(
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch
        )
    
        # =========================
        # 2. Element view
        # =========================
        if self.args.use_element_view and hasattr(data, "x_element"):
            z_element = self.mol_encoder(
                data.x_element,
                data.edge_index_element,
                data.edge_attr_element,
                data.batch_element
            )
        else:
            z_element = z_struct
    
        # =========================
        # 3. SMILES sequence view
        # =========================
        if self.args.use_seq_view and hasattr(data, "seq_input_ids") and hasattr(data, "seq_attention_mask"):
    
            # modify-seq-view: must assign first
            seq_input_ids = data.seq_input_ids
            seq_attention_mask = data.seq_attention_mask
    
            # modify-seq-view: PyG Batch may flatten [B, L] to [B*L]
            if seq_input_ids.dim() == 1:
                seq_input_ids = seq_input_ids.view(-1, self.args.seq_max_len)
    
            if seq_attention_mask.dim() == 1:
                seq_attention_mask = seq_attention_mask.view(-1, self.args.seq_max_len)
    
            seq_input_ids = seq_input_ids.long()
            seq_attention_mask = seq_attention_mask.long()
    
            z_seq = self.seq_encoder(
                seq_input_ids,
                seq_attention_mask
            )
    
            # =========================
            # 4. Tri-view fusion
            # =========================
            z_mol, view_alpha = self.tri_view_fusion(
                z_struct,
                z_element,
                z_seq
            )
    
            self.last_view_alpha = view_alpha
    
        else:
            # fallback: original two-view fusion
            z_fused = torch.cat([z_struct, z_element], dim=-1)
            z_mol = self.shared_fusion_fc(z_fused)
    
        return z_mol
        """
    # modify-tri-view-align
    def multi_view_alignment_loss(self, z_struct, z_element=None, z_seq=None):
        """
        Structure-anchored multi-view projection alignment.
    
        z_struct:  [B, D], enhanced structural view
        z_element: [B, D], element-enhanced view
        z_seq:     [B, D], SMILES sequence view
        """
        if not getattr(self.args, "use_view_align", 0):
            return torch.tensor(0.0, device=z_struct.device)
    
        p_struct = F.normalize(self.struct_proj(z_struct), dim=-1)
    
        loss_terms = []
        weight_terms = []
    
        if z_element is not None:
            p_element = F.normalize(self.element_proj(z_element), dim=-1)
            loss_se = 1.0 - F.cosine_similarity(p_struct, p_element, dim=-1).mean()
            loss_terms.append(getattr(self.args, "align_element_w", 1.0) * loss_se)
            weight_terms.append(getattr(self.args, "align_element_w", 1.0))
    
        if z_seq is not None:
            p_seq = F.normalize(self.seq_proj(z_seq), dim=-1)
            loss_ss = 1.0 - F.cosine_similarity(p_struct, p_seq, dim=-1).mean()
            loss_terms.append(getattr(self.args, "align_seq_w", 1.0) * loss_ss)
            weight_terms.append(getattr(self.args, "align_seq_w", 1.0))
    
        if len(loss_terms) == 0:
            return torch.tensor(0.0, device=z_struct.device)
    
        align_loss = sum(loss_terms) / (sum(weight_terms) + 1e-9)
        return align_loss
        
    # modify-tri-view-align
    def encode_mol(self, data, return_align_loss=False):
        # =========================
        # 1. Enhanced structural view
        # =========================
        z_struct = self.mol_encoder(
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch
        )
    
        # =========================
        # 2. Element view
        # =========================
        z_element = None
        if getattr(self.args, "use_element_view", 1) and hasattr(data, "x_element"):
            z_element = self.mol_encoder(
                data.x_element,
                data.edge_index_element,
                data.edge_attr_element,
                data.batch_element
            )
        else:
            z_element = z_struct
    
        # =========================
        # 3. SMILES sequence view
        # =========================
        z_seq = None
        has_seq = (
            getattr(self.args, "use_seq_view", 0)
            and hasattr(data, "seq_input_ids")
            and hasattr(data, "seq_attention_mask")
        )
    
        if has_seq:
            seq_input_ids = data.seq_input_ids
            seq_attention_mask = data.seq_attention_mask
    
            # PyG Batch may flatten [B, L] to [B*L]
            if seq_input_ids.dim() == 1:
                seq_input_ids = seq_input_ids.view(-1, self.args.seq_max_len)
    
            if seq_attention_mask.dim() == 1:
                seq_attention_mask = seq_attention_mask.view(-1, self.args.seq_max_len)
    
            seq_input_ids = seq_input_ids.long()
            seq_attention_mask = seq_attention_mask.long()
    
            z_seq = self.seq_encoder(
                seq_input_ids,
                seq_attention_mask
            )
    
            # =========================
            # 4. Tri-view fusion
            # =========================
            z_mol, view_alpha = self.tri_view_fusion(
                z_struct,
                z_element,
                z_seq
            )
            self.last_view_alpha = view_alpha
    
        else:
            # fallback: original two-view fusion
            z_fused = torch.cat([z_struct, z_element], dim=-1)
            z_mol = self.shared_fusion_fc(z_fused)
    
        # =========================
        # 5. Multi-view alignment loss
        # =========================
        align_loss = torch.tensor(0.0, device=z_struct.device)
    
        if return_align_loss:
            if has_seq:
                align_loss = self.multi_view_alignment_loss(
                    z_struct=z_struct,
                    z_element=z_element,
                    z_seq=z_seq
                )
            else:
                align_loss = self.multi_view_alignment_loss(
                    z_struct=z_struct,
                    z_element=z_element,
                    z_seq=None
                )
            return z_mol, align_loss
    
        return z_mol

    def data_prepare(self, s_data, q_data, sca_adj, gro_adj, tasks):
        for dname, d in zip(["support", "query"], [s_data, q_data]):
            if d.x is None or d.edge_index is None or d.edge_attr is None:
                raise ValueError(f"[{dname}] has None in required fields")
            if d.edge_index.size(1) != d.edge_attr.size(0):
                raise ValueError(f"[{dname}] edge_index and edge_attr shape mismatch: "
                                 f"{d.edge_index.shape} vs {d.edge_attr.shape}")
            #mnodify-ES
            if d.edge_index.numel() == 0:
                print(f"[Warning] {dname} edge_index is empty, skipping this graph.")
                continue
                
            if d.edge_index.max().item() >= d.x.size(0):
                raise IndexError(f"[{dname}] edge_index out of bounds: max {d.edge_index.max().item()}, "
                                 f"but x size is {d.x.size(0)}")
        
        # s_feat, q_feat = self.encode_mol(s_data), self.encode_mol(q_data)
        # modify-tri-view-align
        s_feat, s_align_loss = self.encode_mol(s_data, return_align_loss=True)
        q_feat, q_align_loss = self.encode_mol(q_data, return_align_loss=True)
        align_loss = (s_align_loss + q_align_loss) / 2.0
        
        s_feat = s_feat.view(len(tasks), -1, s_feat.shape[1]).unsqueeze(1).expand(-1, len(q_data) // len(tasks), -1, -1)
        s_feat = s_feat.contiguous().view(-1, s_feat.shape[-2], s_feat.shape[-1])
        q_feat = q_feat.unsqueeze(1)

        X = torch.cat((s_feat, q_feat), 1)
        s_y = s_data.y[torch.arange(len(s_data)).unsqueeze(1), tasks.repeat_interleave(len(s_data) // len(tasks), 0)]
        q_y = q_data.y[torch.arange(len(q_data)).unsqueeze(1),
        tasks[:, 1:].repeat_interleave(len(q_data) // len(tasks), 0)]
        s_y = s_y.view(len(tasks), -1).repeat_interleave(len(q_data) // len(tasks), 0)

        # connect task-molecules
        s_nan = s_y.isnan()
        q_nan = q_y.isnan()
        edge_w_nan_index = torch.cat((s_nan, q_nan), -1).repeat(1, 2)
        edge_w_ls_temp = torch.cat((s_y, q_y), -1).repeat(1, 2)
        edge_w_ls_temp[edge_w_nan_index] = self.args.rel_nan_w
        edge_type_ls_temp = torch.zeros(edge_w_ls_temp.shape).to(self.device)
        s_index = (tasks.shape[1] + torch.arange(X.shape[1] - 1)).repeat_interleave(tasks.shape[1], -1)
        q_index = torch.tensor([tasks.shape[1] + X.shape[1] - 1]).repeat_interleave(tasks[:, 1:].shape[1], -1)
        mol_index = torch.cat((s_index, q_index), dim=-1).to(self.device)
        s_task_index = torch.arange(tasks.shape[1]).repeat(1, len(s_data) // len(tasks))[0]
        q_task_index = torch.arange(1, tasks.shape[1])
        task_index = torch.cat((s_task_index, q_task_index), dim=-1).to(self.device)
        edge_ls_temp = torch.hstack((torch.vstack((mol_index, task_index)), torch.vstack((task_index, mol_index))))
        edge_ls_temp = edge_ls_temp.unsqueeze(0).repeat_interleave(X.shape[0], 0)

        # connect relation graph
        edge_ls = None
        edge_w_ls = None
        edge_type_ls = None
        for i, (ls, w_ls, type_ls, adj1, adj2) in enumerate(zip(edge_ls_temp, edge_w_ls_temp, edge_type_ls_temp,
                                                                sca_adj, gro_adj)):
            # get the index
            indices1 = torch.nonzero(adj1)
            indices2 = torch.nonzero(adj2)
            # extract the value
            values1 = adj1[indices1[:, 0], indices1[:, 1]]
            values2 = adj1[indices2[:, 0], indices2[:, 1]]
            node_num = i * (tasks.shape[1] + adj1.shape[0])
            if edge_ls is None:
                edge_ls = torch.cat((ls, indices1.t() + tasks.shape[1], indices2.t() + tasks.shape[1]), dim=-1)
                edge_w_ls = torch.cat((w_ls, values1, values2), dim=-1)
                edge_type_ls = torch.cat((type_ls, torch.ones(values1.shape).to(self.device),
                                          torch.tensor([2] * values2.shape[0]).to(self.device)), dim=-1)
            else:

                edge_ls = torch.cat((edge_ls, ls + node_num, indices1.t() + tasks.shape[1] + node_num,
                                     indices2.t() + tasks.shape[1] + node_num), dim=-1)
                edge_w_ls = torch.cat((edge_w_ls, w_ls, values1, values2), dim=-1)
                edge_type_ls = torch.cat((edge_type_ls, type_ls, torch.ones(values1.shape).to(self.device),
                                          torch.tensor([2] * values2.shape[0]).to(self.device)), dim=-1)
        # return X, edge_ls, edge_w_ls, edge_type_ls, tasks
        # modify-tri-view-align
        return X, edge_ls, edge_w_ls, edge_type_ls, tasks, align_loss
        
    """
    def get_embedding(self, s_data, q_data, sca_adj, gro_adj, tasks):
        X, edge_ls, edge_w_ls, edge_type_ls, tasks = self.data_prepare(s_data, q_data, sca_adj, gro_adj, tasks)
        graph_emb = self.relation_net.forward_subgraph_embedding(X, edge_ls, edge_w_ls, edge_type_ls, tasks)
        return graph_emb
        """
    # modify-tri-view-align
    def get_embedding(self, s_data, q_data, sca_adj, gro_adj, tasks):
        X, edge_ls, edge_w_ls, edge_type_ls, tasks, _ = self.data_prepare(
            s_data, q_data, sca_adj, gro_adj, tasks
        )
        graph_emb = self.relation_net.forward_subgraph_embedding(
            X, edge_ls, edge_w_ls, edge_type_ls, tasks
        )
        return graph_emb


    def forward(self, s_data, q_data, sca_adj, gro_adj, tasks):
        # X, edge_ls, edge_w_ls, edge_type_ls, tasks = self.data_prepare(s_data, q_data, sca_adj, gro_adj, tasks)
        # modify-tri-view-align
        X, edge_ls, edge_w_ls, edge_type_ls, tasks, align_loss = self.data_prepare(
            s_data, q_data, sca_adj, gro_adj, tasks
        )
        
        target_s_idx = torch.LongTensor([list(range(tasks.shape[1], tasks.shape[1] + len(s_data) // len(tasks))),
                                         [0] * (len(s_data) // len(tasks))])
        target_q_idx = torch.LongTensor([[tasks.shape[1] + len(s_data) // len(tasks)], [0]])
        support_logit, query_logit, graph_emb = self.relation_net.forward_inductive(X, edge_ls, edge_w_ls, edge_type_ls,
                                                                                    tasks, target_s_idx, target_q_idx,
                                                                                    len(s_data) // len(tasks),
                                                                                    len(q_data) // len(tasks))
        tgt_s_y = s_data.y[torch.arange(len(s_data)).unsqueeze(1), tasks[:, 0].unsqueeze(1).repeat_interleave(
            len(s_data) // len(tasks), 0)].view(len(tasks), -1).repeat_interleave(
            len(q_data) // len(tasks), 0).view(-1, 1)
        tgt_q_y = q_data.y[torch.arange(len(q_data)).unsqueeze(1), tasks[:, 0].unsqueeze(1).repeat_interleave(
            len(q_data) // len(tasks), 0)]

        # return support_logit, query_logit, tgt_s_y, tgt_q_y, graph_emb
        # modify-tri-view-align
        return support_logit, query_logit, tgt_s_y, tgt_q_y, graph_emb, align_loss

