# LLMCoSolver 环境设置指南

## 快速开始

### 方法 1: 使用简化版脚本（推荐）

```bash
bash create_conda_env_simple.sh
```

这个脚本会：
1. 创建名为 `llmcosolver` 的 conda 环境
2. 安装 Python 3.10
3. 安装 PyTorch 2.7.1（CUDA 12.1）
4. 自动安装 `requirements.txt` 中的所有依赖
5. 验证安装是否成功

### 方法 2: 使用完整版脚本

```bash
bash create_conda_env.sh
```

这个脚本会逐个安装依赖包，适合需要更细粒度控制的场景。

## 环境信息

- **环境名称**: `llmcosolver`
- **Python 版本**: 3.10
- **PyTorch 版本**: 2.7.1
- **CUDA 版本**: 12.1
- **主要依赖**:
  - unsloth (高效大模型训练)
  - transformers (HuggingFace 模型库)
  - trl (强化学习训练)
  - datasets (数据集处理)
  - wandb (实验追踪)

## 使用环境

### 激活环境

```bash
conda activate llmcosolver
```

### 运行训练

```bash
# CVRP 问题训练
python main_train.py --problem cvrp --num_train_epochs 1

# FJSP 问题训练
python fjsp_train.py --num_train_epochs 1

# 测试 FJSP 数据集
python test_fjsp_dataset.py
```

### 退出环境

```bash
conda deactivate
```

## 系统要求

- **操作系统**: Linux (推荐 Ubuntu 20.04+)
- **GPU**: NVIDIA GPU with CUDA 12.1 support
- **内存**: 至少 32GB RAM
- **显存**: 至少 16GB VRAM（用于 4-bit 量化训练）
- **磁盘空间**: 至少 50GB 可用空间

## 常见问题

### 1. CUDA 不可用

如果安装后显示 CUDA 不可用，请检查：
```bash
nvidia-smi  # 检查 NVIDIA 驱动
nvcc --version  # 检查 CUDA 版本
```

### 2. 内存不足

如果遇到 OOM 错误，可以：
- 使用 4-bit 量化：`--load_in_4bit`
- 减小批次大小：`--per_device_train_batch_size 2`
- 减小序列长度：`--max_seq_length 10000`

### 3. 重新创建环境

如果需要重新创建环境：
```bash
conda env remove -n llmcosolver -y
bash create_conda_env_simple.sh
```

### 4. 导出环境配置

```bash
conda env export > environment.yml
```

### 5. 从配置文件创建环境

```bash
conda env create -f environment.yml
```

## 验证安装

激活环境后，运行以下命令验证：

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import unsloth; print(f'Unsloth: {unsloth.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
```

## 注意事项

1. 首次安装可能需要 10-30 分钟，取决于网络速度
2. 确保有足够的磁盘空间（至少 50GB）
3. 建议使用稳定的网络连接
4. 如果某些包安装失败，可以单独安装：
   ```bash
   pip install <package_name>
   ```

## 获取帮助

如果遇到问题，可以：
1. 检查 conda 环境：`conda env list`
2. 查看已安装的包：`conda list`
3. 更新 conda：`conda update conda`
4. 清理缓存：`conda clean --all`