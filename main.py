import numpy as np

from time import perf_counter as time

from methods import our_approx, convex_heuristic_approx, line_approx, loss
from plot import plot_res

rng = np.random.default_rng()

import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)  # Disable dubious warnings, for good luck and speed ga

k = 2
space = '-----------------------------------------------------------------'


def sample_roads_singapore(size=1000):
    N = np.load('data/roads_longest.npy')
    length = np.sqrt((N[:, 0, :] - N[:, 1, :]) ** 2).sum(1)
    p = length / np.sum(length)
    N_ = rng.choice(N, size, p=p, replace=False)
    return np.transpose(N_, (0, 2, 1))


def sample_roads_italy(size=1000):
    N = np.load('data/roads_longest_italy.npy')
    length = np.sqrt((N[:, 0, :] - N[:, 1, :]) ** 2).sum(1)
    p = length / np.sum(length)
    N_ = rng.choice(N, size, p=p, replace=False)
    return np.transpose(N_, (0, 2, 1))


def uniform_sample(d=10, size=1000):
    L = rng.uniform(-1, 1, (size, d, 2)).astype(np.float32)
    return L


def get_mvs(count=1000):
    mvs = np.load('data/mvs.npy')
    S, E = mvs[:, :2], mvs[:, 2:]
    miss = np.sqrt((S - E) ** 2).sum(1)
    p = miss / miss.sum()
    I = rng.choice(len(mvs), count, p=p, replace=False)
    L = np.zeros((count, 2, 2))
    L[:, :, 0] = S[I]
    L[:, :, 1] = E[I]
    return L


def one_test(size, test_num):
    if test_num == 0:
        L = uniform_sample(size=size).astype(np.float32)
    elif test_num == 1:
        L = get_mvs(count=size).astype(np.float32)
    elif test_num == 2:
        L = sample_roads_singapore(size=size).astype(np.float32)
    else:
        L = sample_roads_italy(size=size).astype(np.float32)

    t = time()
    C = our_approx(L, k)
    t1 = time() - t
    m1 = loss(L, C)

    t = time()
    C = convex_heuristic_approx(L, k)
    t2 = time() - t
    m2 = loss(L, C)

    t = time()
    C = line_approx(L, k)
    t3 = time() - t
    m3 = loss(L, C)

    # print(np.round([m1,m2,m3],3))
    # print(np.round([t1,t2,t3],3))
    return [m1, m2, m3], [t1, t2, t3]


def test(test_num, test_count=10, set_up=False):
    if set_up:
        print('Starting set up, for good measure.')
        t = time()
        one_test(100, test_num)
        print('Set up done, took', np.round(time() - t, 3), 's.')

    R = np.arange(200, 1001, 100)
    T, M = [[] for _ in R], [[] for _ in R]
    for num in range(test_count):
        print('Starting test number:', num)
        t = time()
        for i, r in enumerate(R):
            t_ = time()
            M_r, T_r = one_test(r, test_num)
            M[i].append(M_r)
            T[i].append(T_r)
            print('Done on sample of size', r, 'took', np.round(time() - t_, 3), 's.')
        print('Done on test number:', num, 'took', np.round(time() - t, 3), 's.')
        print(space)

    M, T = np.array(M), np.array(T)
    return R, M, T


def run_all_tests(test_count=100):
    print('Starting test for uniform sample.')
    print(space)
    R, M, T = test(0, test_count, True)
    np.savez('res/Uniform.npz', R=R, M=M, T=T)
    print('Done on the test for uniform sample.')
    print(space)

    print('Starting test for motion vectors sample.')
    print(space)
    R, M, T = test(1, test_count, False)
    np.savez('res/MV.npz', R=R, M=M, T=T)
    print('Done on the test for motion vectors sample.')
    print(space)

    print('Starting test for Singapore roads sample.')
    print(space)
    R, M, T = test(2, test_count, False)
    np.savez('res/Singapore.npz', R=R, M=M, T=T)
    print('Done on the test for Singapore roads sample.')
    print(space)

    print('Starting test for Italy roads sample.')
    print(space)
    R, M, T = test(3, test_count, False)
    np.savez('res/Italy.npz', R=R, M=M, T=T)
    print('Done on the test for Italy roads sample.')
    print(space)

import matplotlib.pyplot as plt
def plot_all_tests():
    plt.rcParams.update({'font.size': 100})
    plt.rcParams.update({'lines.linewidth': 50})
    plt.rcParams['figure.figsize'] = (30, 15)

    names = ['Uniform', 'MV', 'Singapore', 'Italy']
    for name in names:
        dict = np.load('res/' + name + '.npz')
        R, M, T = dict['R'], dict['M'], dict['T']
        plot_res(R, M, T, name)


if __name__ == '__main__':
    run_all_tests()
    # plot_all_tests()
