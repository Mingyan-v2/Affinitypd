import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from model import GATAffinityPredictor
from dataset import get_dataloaders

# 训练超参数配置
BATCH_SIZE = 1           # 批次大小
EPOCHS = 30              # 训练总轮数
LEARNING_RATE = 0.001    # Adam优化器学习率
HIDDEN_DIM = 64          # 模型隐藏层维度，与model.py中定义一致
TEST_RATIO = 0.2         # 测试集划分比例
CSV_DATA_PATH = "demo_data.csv"  # 训练数据文件路径
MODEL_SAVE_PATH = "best_model.pth"  # 最优模型权重保存路径

# 配置训练设备，这里默认使用CPU
DEVICE = torch.device("cpu")
print(f"使用设备: {DEVICE}")

# 加载并划分数据集，生成训练集和测试集的数据加载器
train_loader, test_loader = get_dataloaders(
    csv_path=CSV_DATA_PATH,
    batch_size=BATCH_SIZE,
    test_ratio=TEST_RATIO
)

# 初始化模型、优化器和损失函数
model = GATAffinityPredictor(hidden_dim=HIDDEN_DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.MSELoss()  # 亲和力回归任务常用均方误差损失

# 用于记录每轮的训练损失和测试损失
train_loss_list = []
test_loss_list = []
best_test_loss = float("inf")  # 初始化最优测试损失为无穷大，用于保存最优模型

print("=" * 60)
print("开始训练 GAT 亲和力预测模型")
print("=" * 60)

# 训练主循环
for epoch in range(1, EPOCHS + 1):
    # -------------------------- 训练阶段 --------------------------
    model.train()  # 将模型切换为训练模式（启用Dropout、BatchNorm等训练层）
    train_total_loss = 0.0  # 累计当前epoch所有批次的训练损失

    for batch in train_loader:
        batch = batch.to(DEVICE)  # 将批次数据迁移到指定设备
        optimizer.zero_grad()     # 清空优化器中累积的梯度，避免影响当前批次

        # 构造小分子和蛋白的batch索引，用于全局池化区分不同样本
        lig_batch = torch.zeros(batch.x.size(0), dtype=torch.long).to(DEVICE)
        prot_batch = torch.zeros(batch.prot_x.size(0), dtype=torch.long).to(DEVICE)

        # 模型前向传播，得到亲和力预测值
        pred = model(
            batch.x,
            batch.edge_index,
            lig_batch,
            batch.prot_x,
            batch.prot_edge_index,
            prot_batch
        )

        # 计算当前批次的损失（预测值与真实pKd标签的MSE）
        loss = criterion(pred.squeeze(), batch.y)
        loss.backward()  # 反向传播，计算模型参数的梯度
        optimizer.step() # 优化器更新模型参数
        train_total_loss += loss.item()  # 累加当前批次损失

    # 计算当前epoch的平均训练损失
    train_avg_loss = train_total_loss / len(train_loader)
    train_loss_list.append(train_avg_loss)

    # -------------------------- 测试阶段 --------------------------
    model.eval()  # 将模型切换为评估模式（关闭Dropout等训练层）
    test_total_loss = 0.0
    with torch.no_grad():  # 关闭梯度计算，节省显存并加速推理
        for batch in test_loader:
            batch = batch.to(DEVICE)
            # 同样构造batch索引
            lig_batch = torch.zeros(batch.x.size(0), dtype=torch.long).to(DEVICE)
            prot_batch = torch.zeros(batch.prot_x.size(0), dtype=torch.long).to(DEVICE)

            # 模型前向传播，仅计算损失，不更新参数
            pred = model(
                batch.x,
                batch.edge_index,
                lig_batch,
                batch.prot_x,
                batch.prot_edge_index,
                prot_batch
            )
            loss = criterion(pred.squeeze(), batch.y)
            test_total_loss += loss.item()

    # 计算当前epoch的平均测试损失
    test_avg_loss = test_total_loss / len(test_loader)
    test_loss_list.append(test_avg_loss)

    # 如果当前测试损失优于历史最优，保存模型权重
    if test_avg_loss < best_test_loss:
        best_test_loss = test_avg_loss
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Epoch {epoch:2d} | 最优模型已保存 | 训练Loss: {train_avg_loss:.4f} | 测试Loss: {test_avg_loss:.4f}")
    else:
        print(f"Epoch {epoch:2d} | 训练Loss: {train_avg_loss:.4f} | 测试Loss: {test_avg_loss:.4f}")

# -------------------------- 绘制并保存损失曲线 --------------------------
plt.figure(figsize=(10, 5))
plt.plot(train_loss_list, label="Train Loss", color="#1f77b4")
plt.plot(test_loss_list, label="Test Loss", color="#ff7f0e")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Loss Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("loss_curve.png", dpi=300, bbox_inches="tight")
plt.show()

print("=" * 60)
print(f"训练完成！最优测试Loss: {best_test_loss:.4f}")
print(f"模型已保存: {MODEL_SAVE_PATH}")
print("=" * 60)