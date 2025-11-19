import sys
import os
import unittest
from unittest.mock import patch, MagicMock
import torch  # Добавляем импорт torch

# Добавляем путь к src для импорта
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.dataset import CustomImageDataset
    from src.model import SimpleCNN
    IMPORTS_SUCCESS = True
except ImportError as e:
    print(f"Ошибка импорта: {e}")
    IMPORTS_SUCCESS = False

@unittest.skipIf(not IMPORTS_SUCCESS, "Модули не импортированы")
class TestCustomImageDataset(unittest.TestCase):
    
    def setUp(self):
        """Настройка перед каждым тестом"""
        self.sample_paths = ['data/sample_images/cat.jpg', 'data/sample_images/dog.jpg']
        self.sample_labels = [0, 1]
    
    def test_dataset_creation(self):
        """Тест создания датасета"""
        dataset = CustomImageDataset(self.sample_paths, self.sample_labels)
        
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.mode, 'train')
    
    def test_get_item(self):
        """Тест получения элемента по индексу"""
        dataset = CustomImageDataset(self.sample_paths, self.sample_labels)
        
        # Тестируем получение первого элемента
        image, label = dataset[0]
        
        # Проверяем типы и формы
        self.assertEqual(label.item(), 0)
        self.assertEqual(image.dim(), 3)  # Должен быть тензор [C, H, W]
    
    def test_default_transforms(self):
        """Тест преобразований по умолчанию"""
        train_dataset = CustomImageDataset(self.sample_paths, self.sample_labels, mode='train')
        val_dataset = CustomImageDataset(self.sample_paths, self.sample_labels, mode='val')
        
        # Проверяем что преобразования созданы
        self.assertIsNotNone(train_dataset.transform)
        self.assertIsNotNone(val_dataset.transform)
    
    def test_label_types(self):
        """Тест типов меток"""
        dataset = CustomImageDataset(self.sample_paths, self.sample_labels)
        
        for i in range(len(dataset)):
            image, label = dataset[i]
            # Метка должна быть тензором типа long
            self.assertEqual(label.dtype, torch.int64)

@unittest.skipIf(not IMPORTS_SUCCESS, "Модули не импортированы")
class TestSimpleCNN(unittest.TestCase):
    
    def test_model_creation(self):
        """Тест создания модели"""
        model = SimpleCNN(num_classes=2)
        
        # Проверяем что модель создана
        self.assertIsNotNone(model)
        
        # Проверяем прямой проход
        test_input = torch.randn(2, 3, 224, 224)
        output = model(test_input)
        
        self.assertEqual(output.shape[0], 2)  # batch size
        self.assertEqual(output.shape[1], 2)  # num_classes

if __name__ == '__main__':
    print("Запуск тестов...")
    unittest.main(verbosity=2)
