#! /usr/bin/env python

# Python imports
import time

# Module imports
import numpy as np


def test_function(a, b):

    c = a + b
    c = a * 7
    c = b / 3
    c = a.flatten()

    return True


def main():

    dim = 1000
    iterations = int(1e3)
    a_2d = np.random.rand(dim, dim)
    b_2d = np.random.rand(dim, dim)

    a_3d = a_2d.reshape((1, dim, dim))
    b_3d = b_2d.reshape((1, dim, dim))

    start_2d = time.time()
    for i in range(iterations):
        val = test_function(a_2d, b_2d)
    end_2d = time.time()

    start_3d = time.time()
    for i in range(iterations):
        val = test_function(a_3d, b_3d)
    end_3d = time.time()

    print(f"2D:\t{end_2d - start_2d}")
    print(f"3D:\t{end_3d - start_3d}")


main()
