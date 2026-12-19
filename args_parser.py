import argparse

def args_parser():
    parser = argparse.ArgumentParser()
    # exp
    parser.add_argument("--exp_name", default="run", type=str,
                        help="Experiment name")
    parser.add_argument("--dump_path", default="Log/", type=str,
                        help="Experiment dump path")
    parser.add_argument("--exp_id", default="", type=str,
                        help="Experiment ID")
    parser.add_argument("--cuda", default=1, type=int)
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--random_seed", default=0, type=int)

    # dataset
    parser.add_argument("--data_root", default='./data/', type=str)
    parser.add_argument("--dataset", default='tox21', type=str)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--chunk_size", default=5000, type=int)

    # mol encoder
    parser.add_argument("--mol_num_layer", default=5, type=int)
    parser.add_argument("--emb_dim", default=300, type=int)
    parser.add_argument("--JK", default='last', type=str)
    parser.add_argument("--mol_dropout", default=0.2, type=float)
    parser.add_argument("--mol_graph_pooling", default='mean', type=str)
    parser.add_argument("--mol_gnn_type", default='gin', type=str)
    parser.add_argument("--mol_batch_norm", default=1, type=int)
    parser.add_argument("--mol_pretrain_load_path", default=None)

    # relation net
    parser.add_argument("--rel_layer", default=2, type=int)
    parser.add_argument("--rel_top_k", default=None, type=int)
    parser.add_argument("--rel_dropout", default=0.4, type=float)
    parser.add_argument("--rel_pre_dropout", default=0.1, type=float)
    parser.add_argument("--rel_nan_type", default='nan', type=str, choices=['nan', '0', '1'])
    parser.add_argument("--rel_hidden_dim", default=128, type=int)
    parser.add_argument("--rel_batch_norm", default=1, type=int)
    parser.add_argument("--rel_norm", default=1, type=int)
    parser.add_argument("--rel_nan_w", default=2, type=float)  # 0 or 2
    parser.add_argument("--num_relation_attr", default=3, type=int)

    # maml
    parser.add_argument("--inner_lr", default=5e-1, type=float)
    parser.add_argument("--meta_lr", default=1e-3, type=float)
    parser.add_argument("--weight_decay", default=5e-5, type=float)
    parser.add_argument("--second_order", default=1, type=int)
    parser.add_argument("--inner_update_step", default=1, type=int)
    parser.add_argument("--inner_tasks", default=10, type=int)

    # few-shot
    parser.add_argument("--episode", default=2000, type=int)
    parser.add_argument("--n_support", default=10, type=int)
    parser.add_argument("--n_query", default=16, type=int)
    parser.add_argument("--eval_step", default=10, type=int)
    parser.add_argument("--test_batch_size", default=128, type=int)
    parser.add_argument("--train_auxi_task_num", default=None, type=int)
    parser.add_argument("--test_auxi_task_num", default=None, type=int)
    parser.add_argument("--task_batch_size", default=256, type=int)

    # contrastive
    parser.add_argument("--nce_t", default=0.08, type=float)
    parser.add_argument("--contr_w", default=0.05, type=float)

    # meta training selector
    parser.add_argument("--pool_num", default=10, type=int)
    parser.add_argument("--task_lr", default=5e-4, type=float)

    # auxiliary selector
    parser.add_argument("--auxi_lr", default=5e-4, type=float)
    parser.add_argument("--auxi_norm", default=0, type=int)
    parser.add_argument("--s_weight", default=0.3, type=float)
    parser.add_argument("--q_weight", default=0.7, type=float)
    parser.add_argument("--auxi_gamma", default=0.95, type=float)
    
    #modify-element
    parser.add_argument("--use_element_view", default=1, type=int,
                    help="Whether to use the element view (1: use, 0: skip)")

    # modify-seq-view
    parser.add_argument("--use_seq_view", default=1, type=int,
                        help="Whether to use SMILES sequence view")
    parser.add_argument("--seq_max_len", default=128, type=int,
                        help="Max length of tokenized SMILES sequence")
    parser.add_argument("--seq_vocab_size", default=512, type=int,
                        help="Vocabulary size of SMILES tokenizer")
    parser.add_argument("--seq_emb_dim", default=128, type=int,
                        help="Embedding dimension of SMILES tokens")
    parser.add_argument("--seq_num_layers", default=2, type=int,
                        help="Number of Transformer encoder layers")
    parser.add_argument("--seq_num_heads", default=4, type=int,
                        help="Number of attention heads in Transformer")
    parser.add_argument("--seq_ffn_dim", default=300, type=int,
                        help="Feed-forward hidden dimension in Transformer")
    parser.add_argument("--seq_dropout", default=0.1, type=float,
                        help="Dropout of SMILES Transformer encoder")
    parser.add_argument("--fusion_dropout", default=0.1, type=float,
                        help="Dropout of tri-view fusion module")
                        
    # modify-tri-view-align
    parser.add_argument("--use_view_align", default=1, type=int,
                        help="Whether to use multi-view alignment loss")
    
    parser.add_argument("--view_align_w", default=0.01, type=float,
                        help="Weight of multi-view alignment loss")
    
    parser.add_argument("--view_proj_dim", default=300, type=int,
                        help="Projection dimension for multi-view alignment")
    
    parser.add_argument("--align_seq_w", default=1.0, type=float,
                        help="Weight of structure-sequence alignment term")
    
    parser.add_argument("--align_element_w", default=1.0, type=float,
                        help="Weight of structure-element alignment term")

    # modify-gate-balance: 门控防坍塌（默认全 0，保持与原行为完全一致，便于消融对照）
    parser.add_argument("--gate_temperature", default=1.0, type=float,
                        help="Temperature applied to gate logits before softmax (>1 softens)")
    parser.add_argument("--gate_entropy_w", default=0.0, type=float,
                        help="Weight of gate entropy bonus (encourages non-collapsed alpha)")
    parser.add_argument("--gate_balance_w", default=0.0, type=float,
                        help="Weight of batch-level view-usage balance loss")
    parser.add_argument("--gate_view_drop", default=0.0, type=float,
                        help="Probability of dropping one view's logit during training only")
    parser.add_argument("--gate_warmup_ratio", default=0.0, type=float,
                        help="Fraction of episodes before gate regularizers ramp up (0=immediate)")
    parser.add_argument("--gate_alpha_floor", default=0.0, type=float,
                        help="Minimum weight per view after softmax (0=disabled). "
                             "alpha = (1-3*floor)*alpha + floor, keeps sum=1")


    args = parser.parse_args()


    if args.rel_nan_w != 0:
        args.num_relation_attr = 4
    if args.rel_top_k is None:
        args.rel_top_k = args.n_support - 1 if args.n_support > 1 else 1

    return args
