import numpy as np
from PIL import Image
import os

# Создаем папку если нет
os.makedirs('data/sample_images', exist_ok=True)

# Создаем простое изображение "кота" (красный квадрат)
cat_img = np.zeros((100, 100, 3), dtype=np.uint8)
cat_img[:, :, 0] = 255  # Красный канал
Image.fromarray(cat_img).save('data/sample_images/cat.jpg')

# Создаем простое изображение "собаки" (синий квадрат)
dog_img = np.zeros((100, 100, 3), dtype=np.uint8)
dog_img[:, :, 2] = 255  # Синий канал
Image.fromarray(dog_img).save('data/sample_images/dog.jpg')

print("Созданы тестовые изображения:")
print("- data/sample_images/cat.jpg (красный квадрат)")
print("- data/sample_images/dog.jpg (синий квадрат)")
