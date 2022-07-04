#! /usr/bin/env python3

# Python imports
import time
import random


def builtin_index(sample_list, sample_indexes, num_iter=1):
    for _ in range(num_iter):
        for idx in sample_indexes:
            tmp = sample_list.index(idx)


def manual_index(sample_list, sample_indexes, num_iter=1):
    for _ in range(num_iter):
        for idx in sample_indexes:
            tmp = sample_list[idx]


def timer(size=1e3, num_iter=1000):

    size = int(size)
    num_iter = int(num_iter)
    sample_list = list(range(size))
    sample_indexes = [random.randrange(0, size) for _ in sample_list]

    print("Timing builtin...")
    builtin_start = time.time()
    builtin_index(sample_list, sample_indexes, num_iter=num_iter)
    builtin_end = time.time()

    print("Timing manual...")
    manual_start = time.time()
    manual_index(sample_list, sample_indexes, num_iter=num_iter)
    manual_end = time.time()

    print(
        f"builtin:\t{builtin_end - builtin_start:.4f}\n"
        f"manual:\t\t{manual_end - manual_start:.4f}\n"
    )


if __name__ == "__main__":
    timer()
