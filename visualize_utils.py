%%writefile "/content/drive/MyDrive/Colab Notebooks/ASRGAN/visualize_utils.py"
# -*- coding: utf-8 -*-
"""Functions for visualization of different super-resolution methods"""
import os
import importlib
import numpy as np
import matplotlib.pyplot as plt
import cv2
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

from model import get_G

MISSING = object()
SAMPLES_DIR = "/content/drive/MyDrive/Colab Notebooks/ASRGAN/samples"


def create_cmap(col1, col2=(0, 0, 0)):
    newcolors = np.zeros((256, 4))
    newcolors[128:, :] = np.array(list(col1) + [1])
    newcolors[:128, :] = np.array(list(col2) + [1])
    return ListedColormap(newcolors)


def import_model(name, input_size, filter_size=(3, 3), trained=MISSING):
    md = importlib.import_module(name)
    model = md.model(input_size=input_size, filter_size=filter_size)
    if trained is not MISSING:
        model.load_weights(trained)
    return model


def cm_to_inch(value):
    return value / 2.54


def make_dirs(subset, model_name='ASRGAN'):
    """Create samples/<subset>/{figures, numpy_results, <model_name> Results} and return their paths."""
    base = os.path.join(SAMPLES_DIR, subset)
    dirs = {'fig': os.path.join(base, 'figures'),
            'npz': os.path.join(base, 'numpy_results'),
            'gen': os.path.join(base, f'{model_name} Results')}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def compare_pred(image_low, image_high, model, name='', save=False, cmap='gist_ncar',
                 tile_number='', subset='train', model_name='ASRGAN', show=True):
    """Plot LR / HR / generated / bicubic. If save=True, write PDF + NPZ + generated NPY
    into samples/<subset>/..."""
    model.eval()

    lr = np.squeeze(image_low)
    hr = np.squeeze(image_high)
    gen = model(lr.reshape(1, lr.shape[0], lr.shape[1], 1).astype(np.float32)).numpy()[0, :, :, 0]
    bic = cv2.resize(lr, dsize=(hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)

    fig, axes = plt.subplots(1, 4, figsize=(cm_to_inch(40), cm_to_inch(10)), dpi=100)
    panels = [(lr,  'Low Resolution #%s' % tile_number, 0),
              (hr,  'High Resolution', -1),
              (gen, 'Generated', -1),
              (bic, 'Bicubic interpolation', 0)]
    for ax, (img, title, vmin) in zip(axes.flat, panels):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=1)
        cax = make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05)
        fig.colorbar(im, cax=cax, orientation='vertical')
        ax.set_title(title, fontsize=12)
        ax.axis('off')
    plt.tight_layout()

    if save:
        d = make_dirs(subset, model_name)
        plt.savefig(os.path.join(d['fig'], 'tiles_%s.pdf' % name))
        np.savez_compressed(os.path.join(d['npz'], 'tiles_%s.npz' % name),
                            low=lr, high=hr, generated=gen, bicubic=bic)
        np.save(os.path.join(d['gen'], 'generated_%s.npy' % name), gen)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return lr, hr, gen, bic


def load_G(g=MISSING):
    G = get_G((1, 48, 48, 1))
    if g is not MISSING:
        G.load_weights(g)
    return G
