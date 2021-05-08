import scipy.sparse
import numpy as np
import time
import pandas as pd


def update_vals(Sm, a, b, c):

    Sm[a, b] = c
    return Sm


def create_new(a, b, c):
    return scipy.sparse.csc_matrix((c, (a, b)))


def main():

    dim = 10
    z = np.zeros(dim)
    ittr = 1000

    # count = 0
    # a = np.zeros((int(dim / 2),2), dtype=int)
    # for i in range(int(dim / 2)):
    #    a[i, :] = count, count + 1
    #    if i % 2 == 1:
    #        count += 1
    # a = a.reshape(dim)

    # count = 1
    # b = np.zeros((int(dim / 2), 2), dtype=int)
    # for i in range(1, int(dim / 2)):
    #    b[i, :] = count, count
    #    if i % 2 == 0:
    #        count += 1
    # b = b.reshape(dim)

    ab = np.array([np.arange(dim), np.arange(dim)])
    while np.unique(ab, axis=1).shape[1] == ab.shape[1]:
        ab = np.cumsum(np.random.randint(0, 2, size=(2, dim)), axis=1)

    a = ab[0, :]
    b = ab[1, :]
    c = np.random.rand(dim)
    ab_1D = a * dim + b
    print(ab_1D)
    ab_1D = pd.factorize(ab_1D, sort=True)[0]
    print(ab_1D)
    ab = np.unique(np.array([a, b]), axis=1)

    c_start = time.time()
    for i in range(ittr):
        S = create_new(a, b, c)
    c_end = time.time()

    u_start = time.time()
    Sm = scipy.sparse.csc_matrix((z, (a, b)))
    for i in range(ittr):
        c_new = np.bincount(ab_1D, weights=c)
        Su = update_vals(Sm, ab[0, :], ab[1, :], c_new)
    u_end = time.time()

    assert (Su - S).nnz == 0
    print(c_end - c_start)
    print(u_end - u_start)


if __name__ == "__main__":
    main()
