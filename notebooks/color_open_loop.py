import marimo

__generated_with = "0.15.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return


@app.cell
def _():
    import os
    dir_path = os.path.dirname(os.path.realpath(__file__))
    os.chdir(dir_path)
    cwd = os.getcwd()
    cwd
    return


@app.cell
def _():
    import subprocess
    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np
    import cv2
    return Path, cv2, np, subprocess


@app.cell
def _():
    import hcipy
    return (hcipy,)


@app.cell
def _(hcipy):
    hcipy.field.make_focal_grid(8, 8).shape
    return


@app.cell
def _():
    import boilerplate.matplotlib as bmpl
    bmpl.set_font('/Users/jsn/Library/Fonts/IBMPlexMono-Regular.otf')
    bmpl.overwrite_defaults()
    return


@app.cell
def _(np):
    def gaussian(x, mu, sigma):
        return np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    return (gaussian,)


@app.cell
def _(np):
    def normalize(channel):
        # Protect against division by zero if the channel is all black
        if channel.max() > 0:
            channel = 255 * (channel - channel.min()) / (channel.max() - channel.min())
        return channel.astype(np.uint8)
    return (normalize,)


@app.cell
def _(np):
    n_wls = 4
    chunksize = 500

    psfs = []
    for i in range(n_wls):
        data_path = f'../data/sim/psf_{i:02}_0000.npy'
        psfs.append(np.load(data_path))
    return chunksize, n_wls, psfs


@app.cell
def _(gaussian, n_wls, np):
    r_weights = gaussian(np.arange(1,n_wls+1,1), 1, n_wls/3)
    g_weights = gaussian(np.arange(1,n_wls+1,1), n_wls/2, n_wls/3)
    b_weights = gaussian(np.arange(1,n_wls+1,1), n_wls, n_wls/3)

    print(r_weights)
    print(g_weights)
    print(b_weights)
    return b_weights, g_weights, r_weights


@app.cell
def _(Path):
    frame_path = Path('frames')
    frame_path.mkdir(exist_ok=True)
    return (frame_path,)


@app.cell
def _(
    b_weights,
    chunksize,
    cv2,
    frame_path,
    g_weights,
    normalize,
    np,
    psfs,
    r_weights,
):
    def _():
        for i in range(chunksize):

            psfs_wls = [el[i] for el in psfs]
            print(psfs[0][i].shape)
            r_channel = normalize(np.tensordot(psfs_wls, r_weights, axes=(0,0)))
            g_channel = normalize(np.tensordot(psfs_wls, g_weights, axes=(0,0)))
            b_channel = normalize(np.tensordot(psfs_wls, b_weights, axes=(0,0)))
            color_image = cv2.merge([b_channel, g_channel, r_channel])
            cv2.imwrite(frame_path/f'color_image_{i:04}.png', color_image)

    _()
    return


@app.cell
def _(subprocess):
    command = [
        'ffmpeg',
        '-framerate', '30',
        '-pattern_type', 'glob',
        '-i', './frames/color_image_*.png',
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-y',
        'hires_color.mp4'
    ]

    print("Executing FFmpeg command...")
    print(f"Command: {' '.join(command)}")

    try:
        # Execute the command
        # check=True will raise a CalledProcessError if the command returns a non-zero exit code
        # capture_output=True and text=True will capture stdout and stderr as strings
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        print("FFmpeg command executed successfully!")
        print("FFmpeg stdout:")
        print(result.stdout)
    except FileNotFoundError:
        print("Error: ffmpeg is not installed or not in your PATH.")
    except subprocess.CalledProcessError as e:
        # This block will run if ffmpeg returns an error
        print("An error occurred while running FFmpeg.")
        print(f"Return code: {e.returncode}")
        print("FFmpeg stderr:")
        print(e.stderr)
    return


if __name__ == "__main__":
    app.run()
