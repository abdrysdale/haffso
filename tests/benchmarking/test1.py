from joblib import Parallel, delayed
from time import sleep

r = Parallel(n_jobs=16, verbose=10)(delayed(sleep)(0.2) for _ in range(16))
