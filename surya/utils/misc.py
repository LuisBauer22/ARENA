# Adapted from Surya (https://github.com/NASA-IMPACT/Surya), surya/utils/misc.py
# Copyright 2025 the Surya authors (NASA-IMPACT / IBM). Licensed under the Apache License 2.0
# (see surya/LICENSE). Modified for this repository by Luis Bauer, 2026.

import numbers
from logging import Logger
from time import time

import numpy as np
import torch
from numpy.lib.stride_tricks import as_strided
from torch.utils.data import DataLoader
import os 
import pandas as pd
#from surya.utils.distributed import print0

def view_as_windows(arr_in: np.ndarray, window_shape, step=1) -> np.ndarray:
    """Rolling window view of the input n-dimensional array.
    Windows are overlapping views of the input array, with adjacent windows
    shifted by a single row or column (or an index of a higher dimension).

    Ref: https://github.com/scikit-image/scikit-image/blob/5e74a4a3a5149a8a14566b81a32bb15499aa3857/skimage/util/shape.py#L97-L247
    Parameters
    """

    # -- basic checks on arguments
    if not isinstance(arr_in, np.ndarray):
        raise TypeError("`arr_in` must be a numpy ndarray")

    ndim = arr_in.ndim

    if isinstance(window_shape, numbers.Number):
        window_shape = (window_shape,) * ndim
    if not (len(window_shape) == ndim):
        raise ValueError("`window_shape` is incompatible with `arr_in.shape`")

    if isinstance(step, numbers.Number):
        if step < 1:
            raise ValueError("`step` must be >= 1")
        step = (step,) * ndim
    if len(step) != ndim:
        raise ValueError("`step` is incompatible with `arr_in.shape`")

    arr_shape = np.array(arr_in.shape)
    window_shape = np.array(window_shape, dtype=arr_shape.dtype)

    if ((arr_shape - window_shape) < 0).any():
        raise ValueError("`window_shape` is too large")

    if ((window_shape - 1) < 0).any():
        raise ValueError("`window_shape` is too small")

    # -- build rolling window view
    slices = tuple(slice(None, None, st) for st in step)
    window_strides = np.array(arr_in.strides)

    indexing_strides = arr_in[slices].strides

    win_indices_shape = (
        (np.array(arr_in.shape) - np.array(window_shape)) // np.array(step)
    ) + 1

    new_shape = tuple(list(win_indices_shape) + list(window_shape))
    strides = tuple(list(indexing_strides) + list(window_strides))

    arr_out = as_strided(arr_in, shape=new_shape, strides=strides)
    return arr_out


def class_from_name(module_name: str, class_name: str) -> object:
    # load the module, will raise ImportError if module cannot be loaded
    m = __import__(module_name, globals(), locals(), [class_name])
    # get the class, will raise AttributeError if class cannot be found
    c = getattr(m, class_name)
    return c


@torch.no_grad()
def throughput(data_loader: DataLoader, model: torch.nn.Module, logger: Logger):
    model.eval()

    for idx, (images, _) in enumerate(data_loader):
        images = images.cuda(non_blocking=True)
        batch_size = images.shape[0]
        for i in range(50):
            model(images)
        torch.cuda.synchronize()
        logger.info("throughput averaged with 30 times")
        tic1 = time()
        for i in range(30):
            model(images)
        torch.cuda.synchronize()
        tic2 = time()
        logger.info(
            f"batch_size {batch_size} throughput {30 * batch_size / (tic2 - tic1)}"
        )



def save_dict_to_csv(data_dict, save_dir, filename, writenone=False, print_save=True):
    """Saves a dictionary to a CSV file.

    Args:
        data_dict: Dictionary where keys become column headers and values (lists) become columns.
        save_dir: Directory path where the CSV file will be saved.
        filename: Name of the CSV file (default: "metrics.csv").
    """
    if writenone:
        # Replace None with 'None' string in all lists before DataFrame creation
        data_dict = {k: ['None' if v is None else v for v in vals] for k, vals in data_dict.items()}
    df = pd.DataFrame(data_dict)
    csv_path = os.path.join(save_dir, filename)
    df.to_csv(csv_path, index=False)
    if print_save:       
        print(f"Saved data to {csv_path}.")
    
    
    
    # df = pd.DataFrame(data_dict)
    # if writenone:
    #     # Replace None/np.nan with 'None' string for all columns
    #     df = df.where(pd.notnull(df), None)
    #     df = df.applymap(lambda x: 'None' if x is None else x)
    # csv_path = os.path.join(save_dir, filename)
    # df.to_csv(csv_path, index=False)
    # print0(f"Saved data to {csv_path}.")
