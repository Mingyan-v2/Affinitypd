# Protein-Ligand Affinity Predictor based on GAT
## 基于图注意力网络(GAT)的蛋白质-小分子结合亲和力预测模型
**Project Type**: Toy GNN Model for Drug-Target Interaction (DTI)
**Framework**: PyTorch 2.5.0 + PyTorch Geometric
**Runtime**: Windows CPU (No GPU required)
**Dataset**: PDBBind

---

## 📌 Project Introduction | 项目介绍
This project builds a dual-branch Graph Attention Network (GAT) to predict the binding affinity (pKd) between small molecules and proteins.
It is a lightweight toy model for drug discovery research, including data preprocessing, model training, validation and interactive inference.

本项目搭建**双分支图注意力网络(GAT)**，用于预测小分子与蛋白质的结合亲和力(pKd)。属于药物发现领域轻量化演示模型，完整包含数据预处理、模型训练、验证、交互式推理全流程。

---

## 🏗️ Model Architecture | 模型架构
1. **Small Molecule Encoder**: 2-layer GAT (7-dimensional atomic features)
2. **Protein Encoder**: 2-layer GAT (20-dimensional amino acid one-hot features)
3. **Feature Fusion**: Concatenate molecular & protein global features
4. **Regression Head**: MLP for pKd prediction

**整体流程**:
SMILES → Molecular Graph → GAT Encoder → Molecular Vector
Protein Sequence → Protein Graph → GAT Encoder → Protein Vector
Feature Fusion → MLP → Predict pKd

---

## 🛠️ Environment & Installation | 环境配置
### 1. Python Version
Python >= 3.9

### 2. Install Dependencies
```bash
pip install -r requirements.txt