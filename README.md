# FGHS: Fine-Grained and Hierarchical Structure Learning for Few-Shot Molecular Property Prediction

This repository is the implementation of FGHS (FGHS: Fine-Grained and Hierarchical Structure Learning for Few-Shot Molecular Property Prediction).

## Framework
<img src="FGHS/framework.png" alt="framework" style="zoom: 100%;" />
 


## Environment

To run the code successfully, the following dependencies need to be installed:

```
python           3.9
numpy            1.26.4  
pandas           2.3.3 
torch            2.3.1
torch_geometric  2.6.1
torch_scatter    2.1.2
torch-sparse     0.6.18
torch-cluster    1.6.3
torchvision      0.18.1
tqdm             4.67.1 
rdkit            2023.3.2
```

## Implementation

FGHS is implemented in PyTorch and PyTorch Geometric. The experiments are conducted under an episodic few-shot learning setting for molecular property prediction. The code supports three benchmark datasets: Tox21, SIDER, and MUV.

## Datasets

FGHS is evaluated on three public molecular property prediction benchmarks:

- **Tox21**: a toxicity prediction benchmark containing 12 classification tasks.
- **SIDER**: a drug side-effect prediction benchmark containing 27 classification tasks.
- **MUV**: a virtual screening benchmark containing 17 highly imbalanced classification tasks.


The datasets are split at the property-task level rather than by molecule-level ratios. Specifically, a subset of property tasks is used for meta-training, while the remaining property tasks are held out for meta-testing. During each episode, support and query molecules are sampled from the labeled molecules of the selected target task.

| Dataset | Total Tasks | Meta-training Tasks | Meta-testing Tasks |
|---|---:|---:|---:|
| Tox21 | 12 | 9 | 3 |
| SIDER | 27 | 21 | 6 |
| MUV | 17 | 12 | 5 |

The raw datasets used in this study are included in the `data/` directory. Each dataset folder contains the corresponding raw CSV file. When `run.py` is executed for the first time, the program first performs data preprocessing, including parsing SMILES strings with RDKit, converting molecules into graph data, extracting molecular fingerprints and functional-group features, and building task-wise active/inactive molecule indices, and the training process starts automatically after preprocessing is completed.


### Usage

Under the 10-shot setting:

```sh
python run.py --dataset {dataset} --n_support 10 --train_auxi_task_num {num} --test_auxi_task_num {num}
```

Under the 1-shot setting:

```sh
python run.py --dataset {dataset} --n_support 1 --train_auxi_task_num {num} --test_auxi_task_num {num}
```