# MobileOne-S0 PyTorch 复现项目

CVPR 2023 论文《MobileOne: An Improved One Millisecond Mobile Backbone》代码复现。

## 项目内容
- 使用 timm 库加载 Apple 官方 MobileOne-S0 预训练权重
- 对本地游戏截图进行推理测试
- 在 MNIST 数据集上微调实验（冻结特征层，只训分类头）

## 运行环境
- Python 3.12
- torch, torchvision, timm, matplotlib

安装依赖：
```bash
pip install torch torchvision timm matplotlib

使用方法
推理测试：
Bashpython timm_mobileone_demo.py

MNIST 微调：
Bashpython experiment_mnist.py

实验结果
推理 Top-5（输入游戏截图）：fire engine, spotlight, restaurant...
MNIST 微调 3 epoch 后测试准确率：96.71%

详见 loss_curve.png 和 acc_curve.png

参考
原论文：https://arxiv.org/abs/2206.04040
timm 实现：https://github.com/huggingface/pytorch-image-models

本项目为个人课程作业，仅用于保存记录，学习交流!