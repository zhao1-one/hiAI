import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# =======================
# 1. 定义模型
# =======================
class MLP(nn.Module):
    def __init__(self, input_size=28*28, hidden_size=128, num_classes=10):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # 展平
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 28 -> 14
        x = self.pool(F.relu(self.conv2(x)))  # 14 -> 7
        x = x.view(-1, 64*7*7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def get_model(name, num_classes):
    if name == "mlp":
        return MLP(num_classes=num_classes)
    elif name == "cnn":
        return CNN(num_classes=num_classes)
    elif name == "resnet18":
        model = models.resnet18(weights=None)  # 不加载预训练
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    else:
        raise ValueError(f"Unknown model: {name}")
    

# =======================
# 2. 训练 & 验证函数
# =======================
def train(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct = 0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0, 0
    preds, labels = [], []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            preds.extend(pred.cpu().numpy())
            labels.extend(target.cpu().numpy())
    return total_loss / len(loader), correct / len(loader.dataset), preds, labels



# =======================
# 3. 主流程
# =======================
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 数据集 ---
    if args.dataset == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
        in_channels = 1
        num_classes = 10

    elif args.dataset == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
        ])
        train_dataset = datasets.CIFAR10("./data", train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10("./data", train=False, download=True, transform=transform)
        in_channels = 3
        num_classes = 10

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # --- 模型 ---
    model = get_model(args.model, num_classes).to(device)

    # --- 损失 & 优化器 ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # --- 训练过程 ---
    train_losses, train_accs, test_losses, test_accs = [], [], [], []
    for epoch in range(1, args.epochs+1):
        tr_loss, tr_acc = train(model, train_loader, criterion, optimizer, device)
        te_loss, te_acc, preds, labels = evaluate(model, test_loader, criterion, device)

        train_losses.append(tr_loss); train_accs.append(tr_acc)
        test_losses.append(te_loss); test_accs.append(te_acc)

        print(f"Epoch {epoch}: Train Acc={tr_acc:.4f}, Test Acc={te_acc:.4f}")

    # --- 可视化训练曲线 ---
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1); plt.plot(train_losses, label="Train Loss"); plt.plot(test_losses, label="Test Loss"); plt.legend(); plt.title("Loss Curve")
    plt.subplot(1,2,2); plt.plot(train_accs, label="Train Acc"); plt.plot(test_accs, label="Test Acc"); plt.legend(); plt.title("Accuracy Curve")
    plt.show()

    # --- 错误样本 ---
    wrong_images, wrong_labels, wrong_preds = [], [], []
    for img, label in test_dataset:
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            if in_channels == 1: img_tensor = img_tensor  # MNIST
            output = model(img_tensor)
            pred = output.argmax(dim=1).item()
        if pred != label:
            wrong_images.append(img)
            wrong_labels.append(label)
            wrong_preds.append(pred)
    n_show = min(9, len(wrong_images))
    plt.figure(figsize=(9,9))
    for i in range(n_show):
        plt.subplot(3,3,i+1)
        if in_channels == 1:
            plt.imshow(wrong_images[i].squeeze(), cmap="gray")
        else:
            plt.imshow(wrong_images[i].permute(1,2,0))
        plt.title(f"T:{wrong_labels[i]} P:{wrong_preds[i]}", color="red")
        plt.axis("off")
    plt.suptitle("Misclassified Examples", color="red")
    plt.show()

    # --- 混淆矩阵 ---
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(num_classes))
    plt.figure(figsize=(8,8))
    disp.plot(cmap="Blues", values_format="d", ax=plt.gca(), colorbar=False)
    plt.title("Confusion Matrix")
    plt.show()

    # --- 分类报告 ---
    print(classification_report(labels, preds, digits=4))

    # --- 保存模型 ---
    torch.save(model.state_dict(), f"{args.model}_{args.dataset}.pth")
    print(f"模型已保存到 {args.model}_{args.dataset}.pth")



# =======================
# 4. CLI 参数
# =======================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="通用 PyTorch 训练脚本")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "cifar10"], help="选择数据集")
    parser.add_argument("--model", type=str, default="cnn", choices=["mlp", "cnn", "resnet18"], help="选择模型")
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.001, help="学习率")
    args = parser.parse_args()
    main(args)