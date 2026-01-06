import torch
import timm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 数据采集：MNIST 手写数字（只有10MB，几秒下载）
transform = transforms.Compose([
    transforms.Resize(224),  # MobileOne 需要224x224
    transforms.Grayscale(num_output_channels=3),  # 转成3通道
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),  # MNIST 均值方差，重复3次适应3通道
])

train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=64)

# 模型：用 MobileOne-S0，只微调分类头（和之前一样）
model = timm.create_model('mobileone_s0', pretrained=True, num_classes=10)
model.eval()

# 只训练最后分类层（省算力）
for param in model.parameters():
    param.requires_grad = False
for param in model.get_classifier().parameters():
    param.requires_grad = True

device = torch.device('cpu')
model = model.to(device)

optimizer = torch.optim.Adam(model.get_classifier().parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

# 训练 3 epoch（MNIST 数据小，CPU 1-2分钟）
losses = []
accs = []
print("开始训练...")
for epoch in range(3):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    losses.append(running_loss / len(train_loader))
    print(f"Epoch {epoch+1} loss: {losses[-1]:.4f}")

    # 测试
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    accs.append(acc)
    print(f"Test Accuracy: {acc:.2f}%")

# 画图
plt.plot(losses)
plt.title("Training Loss (MNIST)")
plt.savefig("loss_curve.png")
plt.close()

plt.plot(accs)
plt.title("Test Accuracy (MNIST)")
plt.savefig("acc_curve.png")
print("训练完成，生成 loss_curve.png 和 acc_curve.png，")