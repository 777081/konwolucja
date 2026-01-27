import numpy as np
from scipy import ndimage
from skimage import io
from skimage import transform
import matplotlib.pyplot as plt


BAYER = np.array([
    [[0, 1, 0], [1, 0, 0]],
    [[0, 0, 1], [0, 1, 0]] 
])

G_KERN = np.array([
    [0, 0.25, 0],
    [0.25, 0, 0.25],
    [0, 0.25, 0]
])

RB_KERN = np.array([
    [0.25, 0, 0.25],
    [0, 0, 0],
    [0.25, 0, 0.25]
])

V_KERN = np.array([
    [0, 0.5, 0],
    [0, 0, 0],
    [0, 0.5, 0]
])

H_KERN = np.array([
    [0, 0, 0],
    [0.5, 0, 0.5],
    [0, 0, 0]
])

def create_img_mask(mask, shape):
    return np.dstack(
        [
            np.tile(mask[:, :, channel], np.asarray(shape) // len(mask[:, :, channel]))
            for channel in range(mask.shape[-1])
        ]
    )

def avg_area(area, kernel):
    h, w = area.shape[:2]

    px_val = 0
    for i in range(h):
        for j in range(w):
            px_val+= area[i,j]*kernel[i,j]

    return px_val

def demosaic(sensor_image, mask):
    h, w = sensor_image.shape[:2]
    padded = np.pad(sensor_image, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    padded_mask = np.pad(mask, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    output = np.zeros_like(sensor_image)
    for i in range(h):
        for j in range(w):
            px_color = 0
            for k in range(3):
                if mask[i,j,k]>0:
                    px_color = k
                    break

            match px_color:
                case 0:
                    output[i,j,0] = sensor_image[i,j,0]
                    area_g = padded[i:i+3, j:j+3, 1]
                    output[i,j,1] = avg_area(area_g, G_KERN)
                    area_b = padded[i:i+3, j:j+3, 2]
                    output[i,j,2] = avg_area(area_b, RB_KERN)

                case 1:
                    area_r_mask = padded_mask[i:i+3, j:j+3, 0]
                    area_r = padded[i:i+3, j:j+3, 0]
                    area_b = padded[i:i+3, j:j+3, 2]
                    if area_r_mask[0,1] > 0 or area_r_mask[2,1] > 0:
                        output[i,j,0] = avg_area(area_r, V_KERN)
                        output[i,j,2] = avg_area(area_b, H_KERN)
                    else:
                        output[i,j,0] = avg_area(area_r, H_KERN)
                        output[i,j,2] = avg_area(area_b, V_KERN)

                    output[i,j,1] = sensor_image[i,j,1]
                    
                case 2:
                    area_r = padded[i:i+3, j:j+3, 0]
                    output[i,j,0] = avg_area(area_r, RB_KERN)
                    area_g = padded[i:i+3, j:j+3, 1]
                    output[i,j,1] = avg_area(area_g, G_KERN)
                    output[i,j,2] = sensor_image[i,j,2]
    return output




def main():
    image = io.imread("reference.png")
    image = image[:,:,:3]
    img_mask = create_img_mask(BAYER, np.array([256, 256]))
    sensor_image = image * img_mask
    
    reconstructed_image = demosaic(sensor_image, img_mask)


    plt.figure()
    plt.imshow(reconstructed_image)
    plt.axis('off')
    plt.show()

main()