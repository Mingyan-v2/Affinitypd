import torch
from model import GATAffinityPredictor
from utils import smiles_to_pyg_graph, protein_seq_to_pyg_graph

# 模型权重文件路径
MODEL_PATH = "best_model.pth"
# 指定运行设备，这里使用CPU
DEVICE = torch.device("cpu")
# 模型隐藏层维度，与训练时保持一致
HIDDEN_DIM = 64

# 加载训练好的预测模型
def load_predict_model():
    # 初始化GAT亲和力预测模型
    model = GATAffinityPredictor(hidden_dim=HIDDEN_DIM)
    # 加载保存的模型权重，映射到指定设备
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    # 将模型迁移到对应设备
    model.to(DEVICE)
    # 切换为评估模式，关闭Dropout、BatchNorm等训练层
    model.eval()
    return model

# 输入SMILES和蛋白序列，完成亲和力预测
def predict_affinity(model, smiles: str, prot_seq: str):
    # 将小分子SMILES转为图结构数据
    lig_graph = smiles_to_pyg_graph(smiles)
    # 校验SMILES合法性，转换失败直接返回提示
    if lig_graph is None:
        return "❌ 无效 SMILES"

    # 将蛋白氨基酸序列转为图结构数据
    prot_graph = protein_seq_to_pyg_graph(prot_seq)

    # 构造小分子batch索引，单样本全部标记为0
    lig_batch = torch.zeros(lig_graph.x.size(0), dtype=torch.long).to(DEVICE)
    # 构造蛋白batch索引，单样本全部标记为0
    prot_batch = torch.zeros(prot_graph.x.size(0), dtype=torch.long).to(DEVICE)

    # 关闭梯度计算，节省显存、加快推理速度
    with torch.no_grad():
        # 传入模型所需全部参数，执行前向推理
        pred = model(
            lig_graph.x.to(DEVICE),
            lig_graph.edge_index.to(DEVICE),
            lig_batch,
            prot_graph.x.to(DEVICE),
            prot_graph.edge_index.to(DEVICE),
            prot_batch
        )
    # 格式化输出预测的pKd值，保留两位小数
    return f"✅ 预测 pKd = {pred.item():.2f}"

# 程序入口，交互式预测逻辑
if __name__ == "__main__":
    print("=" * 65)
    print("      蛋白质-小分子亲和力预测工具 (GAT模型)      ")
    print("=" * 65)
    # 加载模型
    pred_model = load_predict_model()
    print("模型加载成功！\n")

    # 循环接收用户输入，持续预测
    while True:
        # 读取用户输入的小分子SMILES
        smiles = input("SMILES: ").strip()
        # 读取用户输入的蛋白序列
        seq = input("蛋白质序列: ").strip()
        # 输入quit则退出循环，结束程序
        if smiles == "quit" or seq == "quit":
            break
        # 调用预测函数并打印结果
        print(predict_affinity(pred_model, smiles, seq))
        print("-" * 60)