import numpy as np
import cv2
import os

print("---------------- CREATION D'IMAGES DE TEST --------------")

# Créer des dossiers
os.makedirs("dataset/class0", exist_ok=True)
os.makedirs("dataset/class1", exist_ok=True)

# Créer 20 images de test
for i in range(20):
    # Classe 0: cercles
    img_circle = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(img_circle, (64, 64), 30 + i%10, 255, -1)
    cv2.imwrite(f"dataset/class0/circle_{i}.png", img_circle)
    
    # Classe 1: rectangles
    img_rect = np.zeros((128, 128), dtype=np.uint8)
    x, y = 30 + i%20, 30 + i%20
    w, h = 40 + i%30, 40 + i%30
    cv2.rectangle(img_rect, (x, y), (x+w, y+h), 255, -1)
    cv2.imwrite(f"dataset/class1/rectangle_{i}.png", img_rect)

print(" 40 images de test créées:")
print("   - 20 cercles dans dataset/class0/")
print("   - 20 rectangles dans dataset/class1/")
print("\n🎯 Vous pouvez maintenant exécuter:")
print("   python subject19_maincomparison_final.py")