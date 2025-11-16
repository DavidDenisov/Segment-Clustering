import os
from vidgear.gears import WriteGear
import numpy as np
from mvextractor.videocap import VideoCap
from time import perf_counter as time
import cv2
from statistics import mode

from sklearn.cluster import KMeans

rng = np.random.default_rng()
from helper import get_core,add_points
import customtkinter as tk
from customtkinter import filedialog as fd

tk.set_widget_scaling(1.25)
root = tk.CTk()
root.title('Tracking Demo')
log_col = []
cur_log_row = 6

input_var = tk.StringVar()
output_var = tk.StringVar()
k_var = tk.IntVar(value=2)

max_len,min_sum = tk.IntVar(value=1000),tk.IntVar(value=10)

mask_var = tk.BooleanVar()

def change_scaling_event(new_scaling: str):
    new_scaling_float = float(new_scaling.replace("%", "")) / 100
    tk.set_widget_scaling(new_scaling_float)
    root.update()


import re
def check_num_short(newval):
    if re.match('^[0-9]*$', newval) is not None and len(newval) <= 2:
        return True
    return False


def check_num_long(newval):
    if re.match('^[0-9]*$', newval) is not None and len(newval) <= 4:
        return True
    return False
def select_file_input():
    filetypes = [('H.264 mp4 encoded files', '*.mp4')]
    filename = fd.askopenfilename(title='Chose input video',filetypes=filetypes)
    input_var.set(filename)

    S_ = filename.split('/')
    S_ = filename.removesuffix(S_[-1])
    S_ += 'Output.mp4'

    output_var.set(S_)


def select_file_output():
    filetypes = [('MPEG-4 files', '*.mp4')]
    filename = fd.askopenfilename(title='Chose output video',filetypes=filetypes)
    output_var.set(filename)

def init():
    check_num_wrapper = (root.register(check_num_short), '%P')
    label = tk.CTkLabel(master=root,text="Clusters: ")
    e = tk.CTkEntry(master=root, textvariable=k_var, width=40, validate='key',validatecommand=check_num_wrapper)
    scale = tk.CTkSlider(master=root, width=205, from_=1, to=8,number_of_steps=7,variable=k_var)
    label.grid(column=0, row=0,sticky='SE')
    e.grid(column=1, row=0,sticky='W')
    scale.grid(column=1, row=1,sticky='W')

    c = tk.CTkCheckBox(master=root, text="Output Only Mask",variable=mask_var)
    c.grid(column=2, row=1)

    s = tk.CTkLabel(master=root,text="Min # mv in frame: ")
    s.grid(column=0, row=2,sticky='E', pady=(5,0))

    check_num_wrapper = (root.register(check_num_long), '%P')
    e = tk.CTkEntry(master=root, textvariable=min_sum, validate='key', validatecommand=check_num_wrapper)
    e.grid(column=1, row=2,sticky='W')

    s = tk.CTkLabel(master=root,text="Max # mv considered: ")
    s.grid(column=2, row=2,sticky='E')

    e = tk.CTkEntry(master=root, textvariable=max_len, validate='key', validatecommand=check_num_wrapper)
    e.grid(column=3, row=2,sticky='W', pady=(5,0))

    s = tk.CTkLabel(master=root,text="Input file: ")
    s.grid(column=0, row=3,sticky='E', pady=(5,0))

    e = tk.CTkEntry(master=root, textvariable=input_var, width=200)
    e.grid(column=1, row=3,sticky='W', pady=(5,0))

    open_button = tk.CTkButton(root,text='Change input video',command=select_file_input)
    open_button.grid(column=2, row=3,sticky='W')

    s = tk.CTkLabel(master=root,text="Output file: ")
    s.grid(column=0, row=4,sticky='E')

    e = tk.CTkEntry(root, textvariable=output_var, width=200)
    e.grid(column=1, row=4,sticky='W', pady=(5,0))

    open_button = tk.CTkButton(root,text='Change output video',command=select_file_output)
    open_button.grid(column=2, row=4)

    button = tk.CTkButton(root, text='Generate-Demo', command=try_run)
    font = button.cget("font")
    size = font.cget('size')
    font.configure(size= size*2)
    button.grid(column=1, row=5,pady = (5,0))

    l = tk.CTkLabel(root, text="UI Scaling:", anchor="w")
    font = l.cget("font")
    size = font.cget('size')
    font.configure(size=int(size * 1.25))

    m = tk.CTkOptionMenu(root,values=["100%", "125%", "150%", "175%", "200%"],command=change_scaling_event)
    m.set("125%")
    l.grid(column=3, row=3)
    m.grid(column=3, row=4)

    Frame.grid(row=6, column=1)
    root.mainloop()


class logs(tk.CTkFrame):
    def __init__(self, *args, **kwargs):
        super().__init__(*args,root, **kwargs)
        self.l = tk.CTkLabel(self, text="      ", anchor="w")
        self.l.grid(column=0, row=0)
        self.cur_log_row = 0
        self.row = []
        root.update()

    def add_log(self,label,value=None):
        if self.cur_log_row==0:
            self.l.destroy()
        s = tk.CTkLabel(master=self, text=label)
        s.grid(column=0, row=self.cur_log_row, sticky='E')
        if not value is None:
            V = tk.StringVar()
            width = 120
            if np.isreal(value):
                width = 60
                value = str(np.round(value, 2))
            V.set(value)
            e = tk.CTkEntry(master=self, textvariable=V, width=width, state='disabled')
            e.grid(column=1, row=self.cur_log_row, sticky='W', pady=(5, 0))
            self.row.extend([s, e])
        else:
            self.row.extend([s])
        self.cur_log_row += 1
        self.update()

    def deleat_logs(self):
        for item in self.row:
            item.destroy()

        self.row = []
        self.cur_log_row = 0
        self.l = tk.CTkLabel(self, text="      ", anchor="w")
        self.l.grid(column=0, row=0)
def try_run():
    Frame.deleat_logs()
    try:
        run()
    except Exception as E:
        S = E.args[0]
        Frame.add_log('Exception: ', S)


def run():
    t1 = time()
    try:
        os.remove(output_var.get())
    except FileNotFoundError:
        pass
    VC = VideoCap()

    VC.open(input_var.get())
    val, frame, _, _, _ = VC.read()
    if not val:
        print('Invalid Input path')
        Frame.add_log('Exception: ', 'Invalid Input path')
        return

    writer = WriteGear(output=output_var.get())
    n, m, _ = np.shape(frame)
    # writer = cv2.VideoWriter(output_var.get(), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (m,n))

    try:
        writer.execute_ffmpeg_cmd(['-version'])
    except Exception:
        try:
            ffmpeg_path = "/snap/tracking-demo/current/ffmpeg"
            writer = WriteGear(output=output_var.get(), custom_ffmpeg=ffmpeg_path)
            writer.execute_ffmpeg_cmd(['-version'])
        except Exception:
            Frame.add_log('Warning: ', 'No ffmpeg found, output time would increase.')

    def update_logs():
        Frame.deleat_logs()
        Frame.add_log('Init time (s): ', init_time)
        Frame.add_log('Input time (s): ', I_time)

        Frame.add_log('Computation time (s): ', draw_time + t_c_time)
        Frame.add_log('Output time (s): ', O_time)

        Frame.add_log('Total running time (s): ', np.sum([init_time,I_time,draw_time,t_c_time,O_time]))

        Frame.add_log('Frames seen: ', frame_count)

    init_time = time()-t1
    I_time = 0
    t_c_time = 0
    draw_time = 0
    O_time = 0
    frame_count = 0
    # Output_fine = False
    while True:
        if I_time ==0:
            Frame.add_log('Init time (s): ', init_time)
        else:
            update_logs()

        t2 = time()
        Input = []
        r = True
        for _ in range(20):
            frames, mvs = [], []
            ret = True
            for _ in range(10):
                ret, frame, mv, _, _ = VC.read()
                if not ret:
                    break
                frames.append(frame)
                mvs.append(mv)
            if not ret:
                r = False
                break
            Input.append((frames,np.concatenate(mvs).astype(np.float32)))
        if not r:
            break

        I_time += time() - t2
        # print(I_time)
        if O_time ==0:
            Frame.add_log('Input time (s): ', I_time)
        else:
            update_logs()

        # print('Start:')

        for frames,mvs in Input:
            t_ = time()
            P_,S_,E_ = get_core(mvs,min_sum.get(),max_len.get())
            t_c_time += time() - t_
            if not P_ is None:
                t_ = time()
                k = min(k_var.get(),len(P_))
                L = KMeans(n_clusters=k, init='k-means++', n_init=1).fit_predict(P_)
                L = L[::10]

                mask = L==mode(L)
                S, E = [S_[mask]], [E_[mask]]

                t_c_time += time() - t_

                t_ = time()
                mask = add_points(np.zeros_like(frames[0]), S,E)
                draw_time += time() - t_

                t_ = time()
                if mask_var.get():
                    writer.write(mask)
                else:
                    for frame in frames:
                        writer.write(cv2.add(frame,mask))

                O_time += time() - t_
                frame_count += len(frames)

        Frame.add_log('Done', I_time)
        update_logs()


    writer.close()




if __name__ == '__main__':
    Frame = logs()
    init()