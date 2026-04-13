import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 1. Definição da Arquitetura LeNet-5
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # Camada 1: Conv 5x5, 6 filtros. Input esperado: 1x32x32
        self.c1 = nn.Conv2d(1, 6, kernel_size=5, stride=1)
        # Camada 2: AvgPool 2x2, stride 2
        self.s2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # Camada 3: Conv 5x5, 16 filtros
        self.c3 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        # Camada 4: AvgPool 2x2, stride 2
        self.s4 = nn.AvgPool2d(kernel_size=2, stride=2)
        # Camada 5: Conv 5x5, 120 filtros
        self.c5 = nn.Conv2d(16, 120, kernel_size=5, stride=1)
        # Camada 6: Linear 84
        self.f6 = nn.Linear(120, 84)
        # Camada de Saída: 10
        self.output = nn.Linear(84, 10)
        
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.c1(x))
        x = self.s2(x)
        x = self.tanh(self.c3(x))
        x = self.s4(x)
        x = self.tanh(self.c5(x))
        # Flatten
        x = x.view(-1, 120)
        x = self.tanh(self.f6(x))
        x = self.output(x)
        return x

# Configurações
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

# 2. Carregamento dos Datasets
print("Carregando datasets...")
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

# 3. Treinamento (Conforme notebook)
model = LeNet5().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Iniciando treinamento (5 épocas)...")
model.train()
for epoch in range(5):
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Época {epoch+1}/5 finalizada. Perda média: {running_loss/len(train_loader):.4f}")

# 4. Avaliação no Conjunto de Teste
print("\nAvaliando no conjunto de teste...")
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f'Acurácia da rede no conjunto de teste (10.000 imagens): {accuracy:.2f}%')
