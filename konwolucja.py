import numpy as np
from skimage import io
import matplotlib.pyplot as plt

def pad_image(image, base, mode):
    height, width = image.shape[:2]
    v_pad = 0
    h_pad = 0
    if height % base != 0:
        v_pad = base - (height % base)
    
    if width % base != 0
        h_pad = base - (width % base)

    if(v_pad == 0 and h_pad == 0):
        return image

    else:
        pass
        # add padding
    


def apply_kernel(image, kernel, step):
    height, width = image.shape[:2]
    i = 0
    while(i < height):
        j = 0
        while(j < width):
            for r_i, row in enumerate(kernel):
                for p_i, pixel in enumerate(row):
                    for c_i, channel in enumerate(pixel):

