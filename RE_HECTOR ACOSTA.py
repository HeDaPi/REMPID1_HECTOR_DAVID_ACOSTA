import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ✅ Crear carpeta de salida junto al script
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(output_dir, exist_ok=True)

def save_and_show(fig, filename):
    """Guarda la figura en output/ y luego la muestra."""
    fig.savefig(os.path.join(output_dir, filename), bbox_inches='tight', dpi=150)
    plt.show()

# ✅ Rutas corregidas
img1 = cv2.imread(r"C:\Users\tries\OneDrive\Desktop\REM_Hector Acosta\54321.png")
img2 = cv2.imread(r"C:\Users\tries\OneDrive\Desktop\REM_Hector Acosta\12345.png")

# ✅ Validación de carga de imágenes
if img1 is None:
    raise FileNotFoundError("No se pudo cargar img1. Verifica la ruta: 54321.png")
if img2 is None:
    raise FileNotFoundError("No se pudo cargar img2. Verifica la ruta: 12345.png")

if img1.shape != img2.shape:
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# --- Side by side ---
line_thickness = 5
height = img1.shape[0]
line = np.full((height, line_thickness, 3), (0, 0, 255), dtype=np.uint8)
side_by_side = np.hstack((img1, line, img2))
side_by_side_rgb = cv2.cvtColor(side_by_side, cv2.COLOR_BGR2RGB)

fig = plt.figure(figsize=(12, 6))
plt.imshow(side_by_side_rgb)
plt.title('input1 input2')
plt.axis('off')
save_and_show(fig, "01_side_by_side.png")

# --- Addition ---
added = cv2.add(img1, img2)
added_rgb = cv2.cvtColor(added, cv2.COLOR_BGR2RGB)

fig = plt.figure()
plt.imshow(added_rgb)
plt.title('Addition (cv2.add)')
plt.axis('off')
save_and_show(fig, "02_addition.png")

# --- Weighted Addition ---
weighted = cv2.addWeighted(img1, 0.7, img2, 0.3, 0)
weighted_rgb = cv2.cvtColor(weighted, cv2.COLOR_BGR2RGB)

fig = plt.figure()
plt.imshow(weighted_rgb)
plt.title('Weighted Addition (cv2.addWeighted)')
plt.axis('off')
save_and_show(fig, "03_weighted_addition.png")

# --- Subtraction ---
subtracted = cv2.subtract(img1, img2)
subtracted_rgb = cv2.cvtColor(subtracted, cv2.COLOR_BGR2RGB)

fig = plt.figure()
plt.imshow(subtracted_rgb)
plt.title('Subtraction (cv2.subtract)')
plt.axis('off')
save_and_show(fig, "04_subtraction.png")

# --- Bitwise OR ---
or_img = cv2.bitwise_or(img1, img2)
or_img_rgb = cv2.cvtColor(or_img, cv2.COLOR_BGR2RGB)

fig = plt.figure()
plt.imshow(or_img_rgb)
plt.title('Bitwise OR')
plt.axis('off')
save_and_show(fig, "05_bitwise_or.png")

# --- Bitwise XOR ---
xor_img = cv2.bitwise_xor(img1, img2)
xor_img_rgb = cv2.cvtColor(xor_img, cv2.COLOR_BGR2RGB)

fig = plt.figure()
plt.imshow(xor_img_rgb)
plt.title('Bitwise XOR')
plt.axis('off')
save_and_show(fig, "06_bitwise_xor.png")

# --- Bitwise NOT ---
not_img = cv2.bitwise_not(img1)
not_img_rgb = cv2.cvtColor(not_img, cv2.COLOR_BGR2RGB)

fig = plt.figure()
plt.imshow(not_img_rgb)
plt.title('Bitwise NOT (Image 1)')
plt.axis('off')
save_and_show(fig, "07_bitwise_not.png")

print(f"✅ Imágenes guardadas en: {output_dir}")