import pickle

from pathlib import Path
import subprocess
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

from hcipy import *

from PIL import Image

def map_value_to_color(value, colormap='viridis'):

    norm = plt.Normalize(vmin=0, vmax=255)
    cmap = plt.get_cmap(colormap)
    color = cmap(norm(value), bytes=True)

    return color

def array_to_pil_image(arr, size=None, size_multiplier=1, log=False, vmin=None, vmax=None):

    if vmin:
        arr[arr < vmin] = vmin
    
    if vmax:
        arr[arr > vmax] = vmax

    if log:
        arr = np.log10(arr)

    arr = arr - arr.min() # shift up to zero
    arr = arr / arr.max()

    hi = 255

    arr = arr * hi

    arr = arr.astype(np.uint8)
    
    # Create and save the image
    image = Image.fromarray(arr)
    sy, sx = arr.shape

    # used for integer factor sizing
    if size_multiplier > 1:
        image = image.resize((sx*size_multiplier, sy*size_multiplier), Image.Resampling.NEAREST)

    # used for sizing to any scale
    if size:
        image = image.resize(size, Image.Resampling.LANCZOS)

    return image

def make_mp4(save_folder, save_name):
    subprocess.Popen(['ffmpeg', '-y', '-r', '16', '-i', f'{save_folder}/{save_name}_%04d.png', '-vcodec', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', f'./{save_name}.mp4'])

def clear_directory(dir, name):
    dir.mkdir(exist_ok=True, parents=True)
    for fn in sorted(dir.glob(f'{name}*.png')):
        fn.unlink()

def make_gemini_aperture():
    pupil_diameter = 7.701  # meter
    spider_width = 0.01 # meter
    spider_support_vane = 0.014 # meter
    central_obscuration_ratio = 1.2968/7.701
    spider_offset = [0, 0.34]  # meter

    spider_offset = np.array(spider_offset)

    mirror_edge1 = (pupil_diameter / (2 * np.sqrt(2)), pupil_diameter / (2 * np.sqrt(2)))
    mirror_edge2 = (-pupil_diameter / (2 * np.sqrt(2)), pupil_diameter / (2 * np.sqrt(2)))
    mirror_edge3 = (pupil_diameter / (2 * np.sqrt(2)), -pupil_diameter / (2 * np.sqrt(2)))
    mirror_edge4 = (-pupil_diameter / (2 * np.sqrt(2)), -pupil_diameter / (2 * np.sqrt(2)))

    obstructed_aperture = make_obstructed_circular_aperture(pupil_diameter, central_obscuration_ratio)

    spider1 = make_spider(spider_offset, mirror_edge1, spider_support_vane)
    spider2 = make_spider(spider_offset, mirror_edge2, spider_width)
    spider3 = make_spider(-spider_offset, mirror_edge3, spider_width)
    spider4 = make_spider(-spider_offset, mirror_edge4, spider_width)

    def func(grid):
        return obstructed_aperture(grid) * spider1(grid) * spider2(grid) * spider3(grid) * spider4(grid)
    return func

def main():

    wavelength_wfs = 750e-9
    telescope_diameter = 7.701

    dt = 1

    # probably revisit these numbers at some point?
    distance_between_pwfs_pupils = 72 # pixels
    diameter_of_pwfs_pupils = 60 # pixels
    pupil_grid_diameter = distance_between_pwfs_pupils/diameter_of_pwfs_pupils * telescope_diameter
    pupil_grid = make_pupil_grid(diameter_of_pwfs_pupils, diameter=pupil_grid_diameter)

    wfs_len = 240
    pwfs_grid = make_pupil_grid(wfs_len, diameter=2*pupil_grid_diameter)

    # here we can replace w/ gemini eventually
    telescope_aperture = evaluate_supersampled(make_gemini_aperture(), pupil_grid, 4)


    pwfs_optics = PyramidWavefrontSensorOptics(pupil_grid, pwfs_grid, separation=pupil_grid_diameter, pupil_diameter=telescope_diameter, wavelength_0=wavelength_wfs, q=3)
    num_steps = 256
    pwfs = ModulatedPyramidWavefrontSensorOptics(pwfs_optics, 3*wavelength_wfs/telescope_diameter, num_steps=num_steps)


    #add noise here
    camera = NoiselessDetector(pwfs_grid)

    wf = Wavefront(telescope_aperture, wavelength_wfs)
    wf.total_power = 1

    save_folder = Path('./slow_modulation_pwfs/')
    save_name = 'slow_modulation_pwfs'
    clear_directory(save_folder, save_name)

    wfs_wf = pwfs.forward(wf)
    for i,el in enumerate(wfs_wf):
        camera.integrate(el, dt/num_steps)
        img = camera.read_out()
        img /= np.sum(img)
        img = array_to_pil_image(img.shaped)
        save_path = save_folder / f'{save_name}_{i:04}.png'
        img.save(save_path)
        print(f'Saving to {save_path}')

    make_mp4(save_folder, save_name)


if __name__=='__main__':
    main()