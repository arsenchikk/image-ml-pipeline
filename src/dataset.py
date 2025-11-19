import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

class CustomImageDataset(Dataset):
    """
    Умный загрузчик изображений для обучения нейросетей
    """
    
    def __init__(self, file_paths, labels, transform=None, mode='train'):
        self.file_paths = file_paths
        self.labels = labels
        self.mode = mode
        self.transform = transform or self.get_default_transform(mode)
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        # Загружаем изображение
        image = cv2.imread(self.file_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        label = self.labels[idx]
        
        # Применяем преобразования
        if self.transform:
            image = self.transform(image=image)['image']
        
        return image, torch.tensor(label, dtype=torch.long)
    
    @staticmethod
    def get_default_transform(mode):
        """Настройка преобразований для обучения и тестирования"""
        if mode == 'train':
            return A.Compose([
                A.Resize(224, 224),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:  # validation
            return A.Compose([
                A.Resize(224, 224),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

# Пример использования
def create_sample_dataloader():
    """Создает пример dataloader для демонстрации"""
    # В реальном проекте здесь будут настоящие пути к изображениям
    sample_paths = ['data/sample_images/cat.jpg', 'data/sample_images/dog.jpg']
    sample_labels = [0, 1]
    
    dataset = CustomImageDataset(sample_paths, sample_labels, mode='train')
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    return dataloader

if __name__ == "__main__":
    # Демонстрация работы
    dataloader = create_sample_dataloader()
    for images, labels in dataloader:
        print(f"Размер батча: {images.shape}")
        print(f"Метки: {labels}")
        break
