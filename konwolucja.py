import numpy as np
from skimage import io, color
import matplotlib.pyplot as plt

# horizontal Sobel kernel
SOBEL_H = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

# vertical Sobel kernel
SOBEL_V = np.array([
    [1, 2, 1],
    [0, 0 ,0],
    [-1, -2, -1]
])

# Laplace kernel
LAPLACE = np.array([
    [0, 1, 0],
    [1, -4, 1],
    [0, 1, 0]
])

# Gaussian kernel
GAUSS = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
]) * 1/16

# sharpening kernel
SHARPENING = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])

def convolve_layer(layer, kernel):
    height, width = layer.shape[:2]
    kh, kw = kernel.shape
    pad_v = kh // 2
    pad_h = kw // 2

    padded = np.pad(layer, ((pad_v, pad_v), (pad_h, pad_h)), mode='edge')
    output = np.zeros_like(layer, dtype=float)

    for i in range(height):
        for j in range(width):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return output

#detect edges with 1 convolution kernel
def detect_edges_1c_lab(image, kernel):
    image = color.rgb2lab(image)
    cL = image[:, :, 0]
    ca = image[:, :, 1]
    cb = image[:, :, 2]
    edges_L = convolve_layer(cL, kernel)
    edges_a = convolve_layer(ca, kernel)
    edges_b = convolve_layer(cb, kernel)
    edges = np.sqrt(edges_L**2 + edges_a**2 + edges_b**2)
    edges /= edges.max()
    return edges

def detect_edges_1c_rgb(image, kernel):
    r = image[:, :, 0]
    g = image[:, :, 1]
    b = image[:, :, 2]
    edges_r = convolve_layer(r, kernel)/255
    edges_g = convolve_layer(g, kernel)/255
    edges_b = convolve_layer(b, kernel)/255
    edges = np.sqrt(edges_r**2 + edges_g**2 + edges_b**2)
    edges /= edges.max()
    return edges

#detect edges using 2 Sobel kernels
def detect_edges_2sobel_lab(image):
    image = color.rgb2lab(image)
    cL = image[:, :, 0]
    ca = image[:, :, 1]
    cb = image[:, :, 2]
    
    #horizontal edges per channel
    edges_L_h = convolve_layer(cL, SOBEL_H)
    edges_a_h = convolve_layer(ca, SOBEL_H)
    edges_b_h = convolve_layer(cb, SOBEL_H)

    #vertical edges per channel
    edges_L_v = convolve_layer(cL, SOBEL_V)
    edges_a_v = convolve_layer(ca, SOBEL_V)
    edges_b_v = convolve_layer(cb, SOBEL_V)

    #combined edges per channel
    edges_L = np.sqrt(edges_L_h**2 + edges_L_v**2)
    edges_a = np.sqrt(edges_a_h**2 + edges_a_v**2)
    edges_b = np.sqrt(edges_b_h**2 + edges_b_v**2)

    #combined and normalized edges
    edges = np.sqrt(edges_L**2 + edges_a**2 + edges_b**2)
    edges /= edges.max()
    return edges

def detect_edges_2sobel_rgb(image):
    r = image[:, :, 0]
    g = image[:, :, 1]
    b = image[:, :, 2]
    
    #horizontal edges per channel
    edges_r_h = convolve_layer(r, SOBEL_H)
    edges_g_h = convolve_layer(g, SOBEL_H)
    edges_b_h = convolve_layer(b, SOBEL_H)

    #vertical edges per channel
    edges_r_v = convolve_layer(r, SOBEL_V)
    edges_g_v = convolve_layer(g, SOBEL_V)
    edges_b_v = convolve_layer(b, SOBEL_V)

    #combined edges per channel
    edges_r = np.sqrt(edges_r_h**2 + edges_r_v**2)
    edges_g = np.sqrt(edges_g_h**2 + edges_g_v**2)
    edges_b = np.sqrt(edges_b_h**2 + edges_b_v**2)

    #combined and normalized edges
    edges = np.sqrt(edges_r**2 + edges_g**2 + edges_b**2)
    edges /= edges.max()
    return edges

# rgb img convolution (for blur and sharpen)
def rgb_convolve(image, kernel):
    r = image[:, :, 0]
    g = image[:, :, 1]
    b = image[:, :, 2]
    output_r = convolve_layer(r, kernel)/255
    output_g = convolve_layer(g, kernel)/255
    output_b = convolve_layer(b, kernel)/255
    output = np.stack([output_r, output_g, output_b], axis=2)
    return output




def main(img_path):
    img = io.imread(img_path)

    # EDGE DETECTION

    edges_sobel_h_lab = detect_edges_1c_lab(img, SOBEL_H)
    edges_sobel_h_rgb = detect_edges_1c_rgb(img, SOBEL_H)
    f, ax = plt.subplots(1,2)
    ax[0].title.set_text("SOBEL KERNEL HORIZONTAL, LAB")
    ax[1].title.set_text("SOBEL KERNEL HORIZONTAL, RGB")
    ax[0].imshow(edges_sobel_h_lab, cmap="gray")
    ax[1].imshow(edges_sobel_h_rgb, cmap="gray")
    plt.show()

    edges_sobel_v_lab = detect_edges_1c_lab(img, SOBEL_V)
    edges_sobel_v_rgb = detect_edges_1c_rgb(img, SOBEL_V)
    f, ax = plt.subplots(1,2)
    ax[0].title.set_text("SOBEL KERNEL VERTICAL, LAB")
    ax[1].title.set_text("SOBEL KERNEL VERTICAL, RGB")
    ax[0].imshow(edges_sobel_v_lab, cmap="gray")
    ax[1].imshow(edges_sobel_v_rgb, cmap="gray")
    plt.show()

    edges_sobel_lab = detect_edges_2sobel_lab(img)
    edges_sobel_rgb = detect_edges_2sobel_rgb(img)

    f, ax = plt.subplots(1,2)
    ax[0].title.set_text("SOBEL KERNEL, LAB")
    ax[1].title.set_text("SOBEL KERNEL, RGB")
    ax[0].imshow(edges_sobel_lab, cmap="gray")
    ax[1].imshow(edges_sobel_rgb, cmap="gray")
    plt.show()

    edges_laplace_lab = detect_edges_1c_lab(img, LAPLACE)
    edges_laplace_rgb = detect_edges_1c_rgb(img, LAPLACE)
    f, ax = plt.subplots(1,2)
    ax[0].title.set_text("LAPLACE KERNEL, LAB")
    ax[1].title.set_text("LAPLACE KERNEL, RGB")
    ax[0].imshow(edges_laplace_lab, cmap="gray")
    ax[1].imshow(edges_laplace_rgb, cmap="gray")
    plt.show()


    # BLUR, SHARPENING

    blurred = rgb_convolve(img, GAUSS)
    plt.figure()
    plt.title("Gaussian blur")
    plt.imshow(blurred)
    plt.axis('off')
    plt.show()

    sharpened = rgb_convolve(img, SHARPENING)
    plt.figure()
    plt.title("Sharpening")
    plt.imshow(sharpened)
    plt.axis('off')
    plt.show()

    
main('reference.png')