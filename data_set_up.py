import osmium
import numpy as np
from mvextractor.videocap import VideoCap
class CounterHandler(osmium.SimpleHandler):
    def __init__(self):
        osmium.SimpleHandler.__init__(self)
        self.num_roads = 0
        self.segments = []
        self.nodes = {}

    def node(self,n):
        self.nodes[n.id] = (n.location.lat,n.location.lon)
        i = len(self.nodes)
        if i%pow(10,6)==0:
            print('Node:',int(len(self.nodes)/pow(10,6)),'million.')

    def way(self, w):
        self.num_roads+=1
        full_coords = []
        for n in w.nodes:
            (x,y) = self.nodes[n.ref]
            full_coords.append((x,y))
        for i in range(len(full_coords)-1):
            self.segments.append([full_coords[i],full_coords[i+1]])

        if self.num_roads % pow(10,6) == 0:
            print('Road:', int(self.num_roads/pow(10,6)),'million.')
        # self.count_hotel(w.tags)

def extract_si():
    h = CounterHandler()
    h.apply_file("data/singapore.osm.pbf")
    N = np.array(h.segments)
    np.save('data/roads.npy', N)

    length = np.square(N[:,0,:]-N[:,1,:]).sum(1)
    k = pow(10,6)
    longest = np.argpartition(length, -k)[-k:]
    np.save('data/roads_longest_italy.npy',N[longest])

def extract_it():
    h = CounterHandler()
    h.apply_file("data/italy_south.osm.pbf")
    N = np.array(h.segments)
    np.save('data/roads_italy.npy', N)

    length = np.square(N[:,0,:]-N[:,1,:]).sum(1)
    k = pow(10,6)
    longest = np.argpartition(length, -k)[-k:]
    np.save('data/roads_longest_italy.npy',N[longest])


def extract_mv():
    VC = VideoCap()
    VC.open('data/clip.mp4')
    VC.read()
    mvs = []
    while True:
        ret, _, mv, _, _ = VC.read()
        if not ret:
            break
        else:
            S_, E_ = mv[:, 3:5], mv[:, 5:7]
            mask = S_[:, 0] != E_[:, 0]
            S, E = S_[mask], E_[mask]
            L_ = np.append([S, E], 1)
            mvs.extend(L_)

    mvs = np.array(mvs)
    np.save('data/mvs.npy', mvs)
    return mvs

if __name__ == '__main__':
    extract_si()
    extract_si()
    extract_mv()
