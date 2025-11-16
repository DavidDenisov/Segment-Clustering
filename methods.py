import numpy as np
rng = np.random.default_rng()
from time import perf_counter as time
from sklearn.cluster import KMeans
from k_lines_means.set_of_lines import SetOfLines
from k_lines_means.coreset_for_k_means_for_lines import CorsetForKMeansForLines
from k_lines_means.parameters_config import ParameterConfig

def get_core(L,core_size=101):
    d = len(L[0])
    S,E = L[:,:,0],L[:,:,1]
    return np.linspace(S, E, core_size).reshape(-1, d)

def our_approx(L,k,core_size=101):
    P = get_core(L,core_size)
    model = KMeans(n_clusters=k, init='k-means++', n_init=1)
    model.fit(P)
    return model.cluster_centers_


def get_core_convex_heuristic(L,half_core_size=51):
    d = len(L[0])
    L1 = np.logspace(0,1,half_core_size,base=2)/2
    # print(L1*2)
    L_ = np.concatenate([L1-0.5,L1])
    L_ = np.delete(L_,half_core_size).reshape((len(L_)-1,1,1))
    L_ = L_.repeat(d,2)
    L_ = L_.repeat(len(L), 1)
    S,E = L[:,:,0],L[:,:,1]
    ans = S*L_ + E* (1-L_)

    #       L1 = np.logspace(0, 1, half_core_size, base=2) / 2
    #       l = np.concatenate([L1 - 0.5, L1])
    #       l = np.delete(l,half_core_size)
    #       l = l.reshape((-1,1)).repeat(d,1)
    #
    #       correct = []
    #       for s,e in zip(S,E):
    #           a = s*l + e*(1-l)
    #           correct.append(a)
    #       C = np.array(correct)
    #       C = C.transpose((1,0,2))
    #       print(np.square(C-ans).sum())

    return ans.reshape(-1,d)


def convex_heuristic_approx(L,k,half_core_size=51):
    P = get_core_convex_heuristic(L,half_core_size)
    model = KMeans(n_clusters=k, init='k-means++', n_init=1)
    model.fit(P)
    return model.cluster_centers_



def rand_approx(L,k):
    count = len(L)*101
    I = rng.choice(len(L),count,replace=True)
    S_,E_ = L[I,:,0],L[I,:,1]
    X = rng.uniform(0,1,count)
    X = np.expand_dims(X,1).repeat(len(S_[0]),1)
    P = S_*X +(1-X)*E_
    model = KMeans(n_clusters=k, init='k-means++', n_init=1)
    model.fit(P)
    return model.cluster_centers_


def line_approx(L,k):
    core_size = 51
    S,E = L[:,:,0],L[:,:,1]
    disp = np.copy(S)
    span = E-S
    lines = SetOfLines(span,disp,weights=np.ones(len(S)))
    par = ParameterConfig()

    C = CorsetForKMeansForLines(par)
    lines_core = C.coreset(lines,k,core_size)
    return lines_core.get_4_approx_points(k).points

def loss(L,C):
    P = get_core(L,10000)
    C = np.expand_dims(C,1)
    P = np.expand_dims(P, 0)
    miss = np.square(P-C).sum(2)
    return np.min(miss,0).mean()


if __name__ == '__main__':
    n,d = 1000,2
    k = 2
    L = rng.uniform(-1,1,(n,d,2)).astype(np.float32)
    t = time()
    C = line_approx(L, k)
    print(np.round(time()-t,3))
    t = time()
    l = loss(L,C)
    print(l,np.round(time() - t, 3))

    t = time()
    C = our_approx(L, k)
    print(np.round(time()-t,3))
    t = time()
    l = loss(L,C)
    print(l,np.round(time() - t, 3))