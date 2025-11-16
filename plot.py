import numpy as np
from numpy.core.defchararray import lower

from methods import our_approx, rand_approx, line_approx, loss
import matplotlib.pyplot as plt
rng = np.random.default_rng()

# Helper to the plot functions, plots a value along error bas corresponding to the 25 and 75 percentiles.
def plot_error(X, y, color, label,ls='-.'):
    s1, s2 = np.percentile(y, 25, 1), np.percentile(y, 75, 1)
    m = np.median(y, 1)
    plt.plot(X,m,ls=ls,color=color,label=label)
    plt.fill_between(X,s1,s2,color=color,alpha=0.25)


def plot_res(R,M,T,name):
    plt.figure()
    plot_error(R, M[:, :, 0], color="red", label="Our")
    plot_error(R, M[:, :, 1], color="blue", label="Integral-Heuristic")
    plot_error(R, M[:, :, 1], color="blue", label="Line-clustering")

    plt.xlim(left=0)
    plt.ylim(bottom=0)
    # plt.axhline(1,c='k')
    plt.ylabel("Loss (MSE)")
    plt.xlabel("Segment count")

    plt.savefig('figs/' + name + '_loss.png', dpi=125, bbox_inches='tight')

    plt.figure()
    plot_error(R, T[:, :, 0], color="red", label="Our")
    plot_error(R, T[:, :, 1], color="blue", label="Integral-Heuristic")
    plot_error(R, T[:, :, 1], color="blue", label="Line-clustering")
    plt.ylabel("Time (s)")
    plt.xlabel("Segment count")
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    # plt.legend(loc='upper center', ncol=3, fancybox=True, bbox_to_anchor=(0.5, 1.5))
    plt.savefig('figs/' + name + '_time.png', dpi=125, bbox_inches='tight')



def plot_example_roads_temp(N,path='demo/temp.png',size=1000):
    length = np.sqrt((N[:, 0, :] - N[:, 1, :]) ** 2).sum(1)
    p = length / np.sum(length)
    N_ = rng.choice(N, size, p=p, replace=False)
    N_ = np.transpose(N_, (0, 2, 1))
    flag = True
    plt.figure()
    for n in N_:
        x1, y1 = n[:, 0]
        x2, y2 = n[:, 1]
        if flag:
            plt.plot([y1, y2], [x1, x2], c='k',lw='5',label='Data',zorder=-1)
            flag = False
        else:
            plt.plot([y1, y2], [x1, x2], c='k', lw='5',zorder=-1)

    C = our_approx(N_, 2)
    print(loss(N_, C))
    plt.scatter(C[:, 1], C[:, 0], c='r', s=1000,label='Our',zorder=1)

    C = line_approx(N_, 2)
    print(loss(N_, C))
    plt.scatter(C[:,1], C[:,0], c='b', s=1000,label='Line-clustering',zorder=1)
    plt.xlabel('longitude (degrees)')
    plt.ylabel('Latitude (degrees)')
    plt.legend(loc='upper center', ncol=3, fancybox=True, bbox_to_anchor=(0.5, 1.2))
    plt.savefig(path, dpi=125, bbox_inches='tight')



def plot_example_roads():
    N = np.load('data/roads_longest.npy')
    plot_example_roads_temp(N,'demo/Sin.png')

    N = np.load('data/roads_longest_italy.npy')
    plot_example_roads_temp(N, 'demo/It.png')


def plot_example_mvs(size=100):
    mvs = np.load('data/mvs.npy')
    S, E = mvs[:, :2], mvs[:, 2:]
    miss = np.sqrt((S - E) ** 2).sum(1)
    p = miss / miss.sum()
    I = rng.choice(len(mvs), size, p=p, replace=False)

    flag = True
    plt.figure()
    for i in I:
        x1, y1 = S[i]
        x2, y2 = E[i]
        if flag:
            plt.arrow(x1,y1,x2-x1,y2-y1,head_width=10,lw=5,color='green',label='Data')
            flag =False
        else:
            plt.arrow(x1, y1, x2 - x1, y2 - y1, head_width=10, lw=5, color='green')

    #   x1,y1 = np.mean(S,0)
    #   x2,y2 = np.mean(E,0)
    #   plt.arrow(x1, y1, x2 - x1, y2 - y1, head_width=15, lw=10,color='k',label='Mean')

    L = np.zeros((size, 2, 2))
    L[:, :, 0] = S[I]
    L[:, :, 1] = E[I]

    C = our_approx(L, 2)
    print(loss(L, C))
    plt.scatter(C[:,0], C[:,1], c='r', s=1000,label='Our')

    C = line_approx(L, 2)
    print(loss(L, C))
    plt.scatter(C[:,0], C[:,1], c='b', s=1000,label='Line-clustering')

    plt.xlabel('Width (pixels)')
    plt.ylabel('Height (pixels)')
    plt.legend(loc='upper center', ncol=4, fancybox=True, bbox_to_anchor=(0.5, 1.2))
    plt.savefig('demo/MV.png', dpi=125, bbox_inches='tight')



def plot_example_unifrom(size=1000):
    L = rng.uniform(-1, 1, (size, 2, 2)).astype(np.float32)

    S, E = L[:, :, 0], L[:, :, 1]

    flag = True
    plt.figure()
    for (x1,y1),(x2,y2) in zip(S,E):
        if flag:
            plt.plot([y1, y2], [x1, x2], c='k', lw='5', label='Data', zorder=-1)
            flag = False
        else:
            plt.plot([y1, y2], [x1, x2], c='k', lw='5', zorder=-1)

    C = our_approx(L, 2)
    print(loss(L, C))
    plt.scatter(C[:,0], C[:,1], c='r', s=1000,label='Our',zorder=1)

    C = line_approx(L, 2)
    print(loss(L, C))
    plt.scatter(C[:,0], C[:,1], c='b', s=1000,label='Line-clustering',zorder=1)

    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend(loc='upper center', ncol=4, fancybox=True, bbox_to_anchor=(0.5, 1.2))
    plt.savefig('demo/Uni.png', dpi=125, bbox_inches='tight')

if __name__ == '__main__':
    plt.rcParams.update({'font.size': 45})
    plt.rcParams.update({'lines.linewidth': 20})
    plt.rcParams['figure.figsize'] = (20, 10)
    plot_example_mvs()