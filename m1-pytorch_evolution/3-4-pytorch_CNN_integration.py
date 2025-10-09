import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# =======================
# 1. 配置参数
# =======================
BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =======================
# 2. 数据加载
# =======================
transform = transforms.Compose([
    transforms.ToTensor(),   # 转 tensor
    transforms.Normalize((0.5,), (0.5,))  # 归一化到 [-1, 1]
])

train_dataset = datasets.MNIST(root="../data", train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root="../data", train=False, transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# =======================
# 3. 定义模型 (CNN)
# =======================
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 28x28 -> 14x14
        x = self.pool(F.relu(self.conv2(x)))  # 14x14 -> 7x7
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    

# =======================
# 4. 训练 & 验证函数
# =======================
def train(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct = 0, 0
    for data, target in loader:
        data, target = data.to(DEVICE), target.to(DEVICE)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()

    return total_loss / len(loader), correct / len(loader.dataset)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct = 0, 0
    preds, labels = [], []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            preds.extend(pred.cpu().numpy())
            labels.extend(target.cpu().numpy())
    return total_loss / len(loader), correct / len(loader.dataset), preds, labels



# =======================
# 5. 主训练流程
# =======================
def main():
    model = CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    train_losses, train_accs = [], []
    test_losses, test_accs = [], []

    for epoch in range(1, EPOCHS+1):
        tr_loss, tr_acc = train(model, train_loader, criterion, optimizer)
        te_loss, te_acc, preds, labels = evaluate(model, test_loader, criterion)

        train_losses.append(tr_loss)
        train_accs.append(tr_acc)
        test_losses.append(te_loss)
        test_accs.append(te_acc)

        print(f"Epoch {epoch}: "
              f"Train Loss={tr_loss:.4f}, Train Acc={tr_acc:.4f}, "
              f"Test Loss={te_loss:.4f}, Test Acc={te_acc:.4f}")
        
    # =======================
    # 6. 可视化训练曲线
    # =======================
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.legend(); plt.title("Loss Curve")

    plt.subplot(1,2,2)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(test_accs, label="Test Acc")
    plt.legend(); plt.title("Accuracy Curve")
    plt.show()    


    # =======================
    # 7. 可视化错误样本
    # =======================
    wrong_images, wrong_labels, wrong_preds = [], [], []
    for img, label in test_dataset:
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(DEVICE)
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
        plt.imshow(wrong_images[i].squeeze(), cmap="gray")
        plt.title(f"T:{wrong_labels[i]} P:{wrong_preds[i]}", color="red")
        plt.axis("off")
    plt.suptitle("Misclassified Examples", color="red")
    plt.show()



    # =======================
    # 8. 混淆矩阵 & 分类报告
    # =======================
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
    plt.figure(figsize=(8,8))
    disp.plot(cmap="Blues", values_format="d", ax=plt.gca(), colorbar=False)
    plt.title("Confusion Matrix")
    plt.show()

    print("分类报告 (precision/recall/F1 per class):")
    print(classification_report(labels, preds, digits=4))


if __name__ == "__main__":
    main()