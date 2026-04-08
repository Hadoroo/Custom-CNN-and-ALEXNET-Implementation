import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model.alexnet import AlexNetMNIST
from model.cnn_2_layer import SimpleCNN

# =========================
# 1. CONFIG
# =========================
BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001
DEVICE = torch.device("cpu")

print("Using device:", DEVICE)

# =========================
# 2. PREPROCESSING
# =========================
train_transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# =========================
# 3. DATASET
# =========================
train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=test_transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# 4. TRAIN FUNCTION
# =========================
def train(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

# =========================
# 5. EVALUATE FUNCTION
# =========================
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total

# =========================
# 6. TRAINING LOOP
# =========================
def run_model(model_class, name):
    print(f"\n===== Training {name} =====")

    model = model_class().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        loss = train(model, train_loader, optimizer, criterion)
        acc = evaluate(model, test_loader)

        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {loss:.4f} - Acc: {acc:.2f}%")

    return model


# =========================
# 7. RUN BOTH MODELS
# =========================
if __name__ == "__main__":
    cnn_model = run_model(SimpleCNN, "SimpleCNN")
    alexnet_model = run_model(AlexNetMNIST, "AlexNetMNIST")