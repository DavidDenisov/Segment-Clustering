import numpy as np
import cv2
from time import perf_counter as time
rng = np.random.default_rng()


def add_points(frame, S_, E_, draw_cluster=False):
    for S, E in zip(S_, E_):
        if draw_cluster:
            D = np.sqrt(np.sum((S - E) ** 2, 1))
            D = np.round(D).astype(int)

            if len(S) > 50:
                mask = rng.choice(len(S), 50, False, p=D / D.sum())
                S, E = S[mask], E[mask]

            V = (S - E) / np.linalg.norm(S - E, 2, 1).reshape(-1, 1)
            dot_product = np.dot(V, np.array([1, 0]))
            angle = np.arccos(dot_product) / np.pi
            for (s, e, c) in zip(S, E, 255 * angle):
                cv2.arrowedLine(frame, s, e, (int(255 - c), 0, int(c)), 10, cv2.LINE_AA, 0, 0.1)
        else:
            for S, E in zip(S_, E_):
                v = np.mean(E - S, 0)
                mid = np.mean(S, 0)

                mid = np.round(mid).astype('int')
                e = np.round(mid + 5 * v).astype('int')
                cv2.arrowedLine(frame, mid, e, (0, 0, 255), 10, cv2.LINE_AA, 0, 0.1)
                cv2.circle(frame, (mid[0], mid[1]), 0, (0, 0, 255), 50)
    return frame


def get_core(mv,min_sum=10,max_len=1_000,core_size=10):
    S_, E_ = mv[:, 3:5], mv[:, 5:7]
    mask = S_[:,0]!=E_[:,0]
    S, E = S_[mask], E_[mask]
    mask = S[:,1]!=E[:,1]
    S, E = S[mask], E[mask]

    D = np.sum((S - E) ** 2, 1).astype(np.float32)


    if len(D) < min_sum:
        return None, None, None
    if len(D) > max_len:
        # mask = np.random.choice(len(D), max_len, False)
        mask = rng.choice(len(D),max_len,False,p=D/D.sum())
        S, E, D = S[mask], E[mask], D[mask]

    # print(t1,time()-t)
    cur = np.linspace(S, E, core_size).reshape(-1, 2)

    V = (S-E) / np.linalg.norm(S-E,2,1).reshape(-1, 1)
    dot_product = np.dot(V, np.array([0,1]))
    angle1 = 180*np.arccos(dot_product)/np.pi
    angle1 = np.max(E)*(angle1%180)/180

    dot_product = np.dot(V, np.array([1,0]))
    angle2 = 180*np.arccos(dot_product)/np.pi
    angle2 = np.max(E)*(angle2%180)/180

    a1,a2 = angle1.reshape(-1, 1).astype(np.float32), angle2.reshape(-1, 1).astype(np.float32)
    a1,a2 = np.repeat(a1,core_size,0),np.repeat(a2,core_size,0)
    P = np.concatenate([cur, a1,a2], 1).astype(np.float32)
    return P, S, E

