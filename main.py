"""
项目统一入口文件 main.py
功能：
  1. 训练模型
  2. 启动交互式亲和力预测
"""
import sys

def show_logo():
    print("=" * 70)
    print(" 🧬  Protein-Ligand Affinity Predictor (GAT Model)  ")
    print(" 基于图注意力网络的蛋白质-小分子结合亲和力预测模型  ")
    print("=" * 70)

def run_train():
    print("\n✅ 开始训练模型...\n")
    exec(open("train.py", encoding="utf-8").read())

def run_predict():
    print("\n✅ 启动交互式预测...\n")
    exec(open("predict.py", encoding="utf-8").read())

if __name__ == "__main__":
    show_logo()

    # ==============================
    # 交互式菜单（双击直接用）
    # ==============================
    print("\n请选择功能：")
    print("  1 → 训练模型")
    print("  2 → 启动交互式预测（输入SMILES+蛋白序列）")
    print("  0 → 退出\n")

    try:
        choice = input("请输入数字(0/1/2)：").strip()

        if choice == "1":
            run_train()
        elif choice == "2":
            run_predict()
        elif choice == "0":
            print("退出程序！")
            sys.exit(0)
        else:
            print("❌ 输入错误，请输入 0 / 1 / 2")

    except KeyboardInterrupt:
        print("\n程序已退出！")