import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys

# Добавляем путь к src для импорта наших модулей
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dataset import CustomImageDataset
from src.model import SimpleCNN

def train_model():
    """Основная функция обучения"""
    
    # Проверяем доступность GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")
    
    # Создаем модель
    model = SimpleCNN(num_classes=2)
    model.to(device)
    
    # Функция потерь и оптимизатор
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Создаем демо-данные (в реальном проекте здесь будут настоящие данные)
    sample_paths = ['data/sample_images/cat.jpg', 'data/sample_images/dog.jpg']
    sample_labels = [0, 1]
    
    train_dataset = CustomImageDataset(sample_paths, sample_labels, mode='train')
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    
    # Цикл обучения
    model.train()
    num_epochs = 3  # Для демонстрации
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        
        for i, (images, labels) in enumerate(train_loader):
            # Перемещаем данные на устройство
            images = images.to(device)
            labels = labels.to(device)
            
            # Обнуляем градиенты
            optimizer.zero_grad()
            
            # Прямой проход
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Обратный проход
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if i % 10 == 0:  # Печатаем каждые 10 батчей
                print(f'Эпоха [{epoch+1}/{num_epochs}], Батч [{i+1}], Потеря: {loss.item():.4f}')
        
        print(f'Эпоха [{epoch+1}/{num_epochs}], Средняя потеря: {running_loss/len(train_loader):.4f}')
    
    print("Обучение завершено!")
    
    # Сохраняем модель
    torch.save(model.state_dict(), 'model.pth')
    print("Модель сохранена как 'model.pth'")
    
    return model

if __name__ == "__main__":
    print("Запуск обучения...")
    train_model()
