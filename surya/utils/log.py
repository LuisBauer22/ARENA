# Adapted from Surya (https://github.com/NASA-IMPACT/Surya), surya/utils/log.py
# Copyright 2025 the Surya authors (NASA-IMPACT / IBM). Licensed under the Apache License 2.0
# (see surya/LICENSE). Modified for this repository by Luis Bauer, 2026.

from functools import wraps
from time import perf_counter

def timing_decorator(func):
    """
    Decorator that measures and prints the execution time of a function.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = perf_counter()
        result = func(*args, **kwargs)
        end_time = perf_counter()
        elapsed_time = end_time - start_time
        print(f"{func.__name__} took {elapsed_time:.2f} seconds to execute.")
        #print(f"Total time is {end_time:.2f}.")
        return result
    return wrapper