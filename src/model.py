import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """
    Простая сверточная нейронная сеть для классификации изображений
    """
    
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        
        # Сверточные слои
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Max pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Полносвязные слои
        self.fc1 = nn.Linear(128 * 28 * 28, 512)  # 224->112->56->28 после 3 пулингов
        self.fc2 = nn.Linear(512, num_classes)
        
        # Dropout для регуляризации
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # Применяем свертки + ReLU + pooling
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        # Вытягиваем в вектор
        x = x.view(-1, 128 * 28 * 28)
        
        # Полносвязные слои
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def create_model(num_classes=2):
    """Создает и возвращает модель"""
    model = SimpleCNN(num_classes=num_classes)
    print(f"Создана модель с {sum(p.numel() for p in model.parameters())} параметрами")
    return model

if __name__ == "__main__":
    # Демонстрация работы модели
    model = create_model()
    
    # Тестовый прогон
    test_input = torch.randn(2, 3, 224, 224)  # Батч из 2 изображений
    output = model(test_input)
    print(f"Входной размер: {test_input.shape}")
    print(f"Выходной размер: {output.shape}")
    print(f"Предсказания: {output}")
