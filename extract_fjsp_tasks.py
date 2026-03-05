"""
提取数据集中所有的 FJSP 任务
判断标准：input 字段包含 "Flexible Job Shop Scheduling"
"""
from datasets import load_dataset
import json
import os

def extract_fjsp_tasks():
    print("=" * 80)
    print("提取所有 FJSP 任务")
    print("=" * 80)
    
    # 加载数据集
    print("\n步骤 1: 加载数据集...")
    ds = load_dataset("roxi88/finetune_jsp_fsp_fjsp")
    print(f"数据集分割: {list(ds.keys())}")
    print(f"训练集大小: {len(ds['train'])}")
    
    # 提取 FJSP 任务
    print("\n步骤 2: 提取 FJSP 任务...")
    print("判断标准: input 字段包含 'Flexible Job Shop Scheduling'")
    
    fjsp_tasks = []
    total_checked = 0
    
    # 遍历训练集
    for i, sample in enumerate(ds['train']):
        total_checked += 1
        
        # 获取 input 字段
        input_data = sample.get('input', '')
        input_str = str(input_data)
        
        # 检查是否包含 "Flexible Job Shop Scheduling"
        # 不区分大小写
        if "flexible job shop scheduling" in input_str.lower():
            fjsp_tasks.append(sample)
            
            # 每找到100个显示一次进度
            if len(fjsp_tasks) % 100 == 0:
                print(f"  已找到 {len(fjsp_tasks)} 条 FJSP 任务...")
    
    print(f"\n检查完成:")
    print(f"  总共检查: {total_checked} 条")
    print(f"  找到 FJSP: {len(fjsp_tasks)} 条")
    
    if len(fjsp_tasks) == 0:
        print("\n警告: 没有找到符合条件的 FJSP 任务！")
        print("请检查判断标准是否正确。")
        
        # 显示前5个样本的 input 内容用于调试
        print("\n前5个样本的 input 内容预览:")
        for i in range(min(5, len(ds['train']))):
            sample = ds['train'][i]
            input_str = str(sample.get('input', ''))[:500]
            print(f"\n样本 {i+1}:")
            print(f"  {input_str}...")
        
        return None
    
    # 划分训练集和测试集
    print("\n步骤 3: 划分训练集和测试集...")
    
    # 80% 训练集，20% 测试集
    split_idx = int(len(fjsp_tasks) * 0.8)
    train_tasks = fjsp_tasks[:split_idx]
    test_tasks = fjsp_tasks[split_idx:]
    
    print(f"  训练集: {len(train_tasks)} 条 ({len(train_tasks)/len(fjsp_tasks)*100:.1f}%)")
    print(f"  测试集: {len(test_tasks)} 条 ({len(test_tasks)/len(fjsp_tasks)*100:.1f}%)")
    
    # 创建输出目录
    print("\n步骤 4: 保存数据...")
    output_dir = "./data/fjsp"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存训练集
    train_file = os.path.join(output_dir, "fjsp_train.json")
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_tasks, f, indent=2, ensure_ascii=False)
    print(f"  训练集已保存: {train_file}")
    
    # 保存测试集
    test_file = os.path.join(output_dir, "fjsp_test.json")
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_tasks, f, indent=2, ensure_ascii=False)
    print(f"  测试集已保存: {test_file}")
    
    # 保存所有 FJSP 任务（可选）
    all_file = os.path.join(output_dir, "fjsp_all.json")
    with open(all_file, 'w', encoding='utf-8') as f:
        json.dump(fjsp_tasks, f, indent=2, ensure_ascii=False)
    print(f"  所有 FJSP 任务已保存: {all_file}")
    
    # 显示样本示例
    print("\n步骤 5: 显示样本示例...")
    
    print(f"\n训练集示例（前3个）:")
    for i in range(min(3, len(train_tasks))):
        print(f"\n--- 训练样本 {i+1} ---")
        print(f"Instruction: {train_tasks[i].get('instruction', '')[:200]}...")
        print(f"Input: {str(train_tasks[i].get('input', ''))[:300]}...")
        print(f"Output: {str(train_tasks[i].get('output', ''))[:300]}...")
    
    # 统计信息
    print("\n步骤 6: 统计信息...")
    
    # 计算平均长度
    avg_instruction_len = sum(len(s.get('instruction', '')) for s in train_tasks) / len(train_tasks)
    avg_input_len = sum(len(str(s.get('input', ''))) for s in train_tasks) / len(train_tasks)
    avg_output_len = sum(len(str(s.get('output', ''))) for s in train_tasks) / len(train_tasks)
    
    print(f"\n训练集统计:")
    print(f"  平均 Instruction 长度: {avg_instruction_len:.2f} 字符")
    print(f"  平均 Input 长度: {avg_input_len:.2f} 字符")
    print(f"  平均 Output 长度: {avg_output_len:.2f} 字符")
    
    # 检查 input 中是否确实包含 "Flexible Job Shop Scheduling"
    print(f"\n验证提取结果:")
    verification_count = 0
    for i, task in enumerate(train_tasks[:10]):  # 检查前10个
        input_str = str(task.get('input', '')).lower()
        if "flexible job shop scheduling" in input_str:
            verification_count += 1
    
    print(f"  前10个训练样本中包含 'Flexible Job Shop Scheduling': {verification_count}/10")
    
    print("\n" + "=" * 80)
    print("提取完成！")
    print("=" * 80)
    
    print(f"\n生成的文件:")
    print(f"  1. {train_file}")
    print(f"  2. {test_file}")
    print(f"  3. {all_file}")
    
    print(f"\n下一步:")
    print(f"  修改 fjsp_train.py 中的 get_dataset() 函数")
    print(f"  从 {train_file} 和 {test_file} 加载数据")
    
    return train_tasks, test_tasks

if __name__ == "__main__":
    train_data, test_data = extract_fjsp_tasks()