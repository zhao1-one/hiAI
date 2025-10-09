import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import yaml
import argparse
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from torchvision import models, datasets
from torch.utils.data import DataLoader


# -----------------------
# 1. 定义模型
# -----------------------
class SimpleCNN(nn.Module):
    def __init__(self, hidden_size=128, dropout=0.5):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 10)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)
        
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
    if name == "MLP":
        return MLP(num_classes=num_classes)
    elif name == "CNN":
        return CNN(num_classes=num_classes)
    elif name == "RESNET18":
        model = models.resnet18(weights=None)  # 不加载预训练
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    elif name == "simplecnn":
        return SimpleCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")        

# -----------------------
# 2. 加载配置
# -----------------------
def load_config(config_path="4-2-config.yaml"):
    with open(config_path, "r") as f:
        yamlMap = yaml.safe_load(f)
        print(f"config.yaml->{yamlMap}")
        return yamlMap


# -----------------------
# 3. 训练和测试
# -----------------------
def train(model, device, train_loader, optimizer, criterion, epoch, log_interval):
    total_loss, correct = 0, 0

    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()

        if batch_idx % log_interval == 0:
            print(f"Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}]  Loss: {loss.item():.6f}\n")

    return total_loss / len(train_loader), correct / len(train_loader.dataset)


def evaluate(model, device, test_loader, criterion):
    model.eval()
    test_loss, correct = 0, 0
    all_preds, all_labels = [], []
    wrong_images, wrong_labels, wrong_preds = [], [], []

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

            if batch_idx == 0:
                print(f"predSize:{pred.size()}, targetSize:{target.size()}")
            correct += pred.eq(target.view_as(pred)).sum().item()

            # 保存预测错误的样本
            for i in range(len(pred)):
                if pred[i].item() != target[i].item():
                    wrong_images.append(data[i].cpu())
                    wrong_labels.append(target[i].item())
                    wrong_preds.append(pred[i].item())

    acc = 100. * correct / len(test_loader.dataset)
    print(f"\nTest set: Avg loss: {test_loss / len(test_loader):.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({acc:.2f}%)\n")
    return test_loss, correct, all_preds, all_labels, wrong_images, wrong_labels, wrong_preds

    
# -----------------------
# 4. 主流程
# -----------------------
def main(args):

    config = load_config(args.config_path)

    if args.epochs: 
        config["train"]["epochs"] = args.epochs
    if args.learning_rate:
        config["train"]["learning_rate"] = args.learning_rate
    if args.batch_size:
        config["dataset"]["batch_size"] = args.batch_size

    # init device
    device = torch.device(config["train"]["device"] if torch.cuda.is_available() else "cpu")

    # dataset
    dataset_name = config["dataset"]["name"]
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
        in_channels = 1

    elif dataset_name == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
        ])
        train_dataset = datasets.CIFAR10("./data", train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10("./data", train=False, download=True, transform=transform)
        in_channels = 3

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # check value not null
    required_vars = ["train_dataset", "test_dataset"]
    for var_name in required_vars:
        if locals().get(var_name) is None:
            raise RuntimeError(f"Required variable {var_name} was not initialized")


    # dataLoade
    batch_size_arg = config["dataset"]["batch_size"]
    train_loader = DataLoader(train_dataset, batch_size=batch_size_arg, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size_arg, shuffle=False)


    # init model
    mode_type = config["model"]["type"]
    num_classes = config["dataset"]["num_classes"]
    model = get_model(mode_type, num_classes).to(device)


    # init lossFun, optimizer
    criterion = nn.CrossEntropyLoss()
    if config["train"]["optimizer"] == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=config["train"]["learning_rate"], momentum=0.9)
    else:
        optimizer = optim.Adam(model.parameters(), lr=config["train"]["learning_rate"])


    # train and evaluate
    train_losses, train_accs, test_losses, test_accs = [], [], [], []
    for epoch in range(1, config["train"]["epochs"] + 1):
        tr_loss, tr_acc = train(model, device, train_loader, optimizer, criterion, epoch, config["output"]["log_interval"])
        te_loss, te_acc, all_preds, all_labels, wrong_images, wrong_labels, wrong_preds = evaluate(model, device, test_loader, criterion)

        train_losses.append(tr_loss); train_accs.append(tr_acc)
        test_losses.append(te_loss); test_accs.append(te_acc)

        print(f"Epoch {epoch}: Train Acc={tr_acc:.4f}, Test Acc={te_acc:.4f}\n")


    # --- train curve ---
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1); plt.plot(train_losses, label="Train Loss"); plt.plot(test_losses, label="Test Loss"); plt.legend(); plt.title("Loss Curve")
    plt.subplot(1,2,2); plt.plot(train_accs, label="Train Acc"); plt.plot(test_accs, label="Test Acc"); plt.legend(); plt.title("Accuracy Curve")
    plt.show()

    # --- wrong_image_graph ---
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

    # --- confusion_matrix ---
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(num_classes))
    plt.figure(figsize=(8,8))
    disp.plot(cmap="Blues", values_format="d", ax=plt.gca(), colorbar=False)
    plt.title("Confusion Matrix")
    plt.show()

    # --- report ---
    print(classification_report(all_labels, all_preds, digits=4))

    # --- save model ---
    torch.save(model.state_dict(), f"{mode_type}_{dataset_name}.pth")
    print(f"模型已保存到 {mode_type}_{dataset_name}.pth")    

# =======================
# 4. CLI 参数
# =======================
if __name__ == "__main__":
    # init parser
    parser = argparse.ArgumentParser(description="PyTorch CNN Training Script with Config")
    parser.add_argument("--config_path", type=str, default="pytorch_evolution/4-2-config.yaml", help="配置文件路径")
    parser.add_argument("--epochs", type=int, help="训练轮数（覆盖配置文件）")
    parser.add_argument("--learning_rate", type=float, help="学习率（覆盖配置文件）")
    parser.add_argument("--batch_size", type=int, help="批大小（覆盖配置文件）")
    args = parser.parse_args()

    main(args)