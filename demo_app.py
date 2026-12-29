import argparse
import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageTk
from qrshadow.files import ROOT, load_json, read_image, write_image
from qrshadow.methods import Parameters, decode
from qrshadow.fast_structure import score_candidates

LABELS = ('原始输入', '全局补偿', 'Sauvola', '局部补偿')
METHODS = ('raw', 'global_norm', 'sauvola', 'local_norm')


class Demo:
    def __init__(self, root):
        self.root = root
        self.p = Parameters(**load_json(ROOT/'configs/frozen.json')['parameters'])
        self.records = {str((ROOT/r['image']).resolve()):r for r in load_json(ROOT/'data/manifest.json')}
        self.case_index = load_json(ROOT/'results/test/case_index.json')
        with (ROOT/'results/test/per_image.csv').open(encoding='utf-8',newline='') as f:
            self.evaluated={(r['image'],r['method']):int(r['success']) for r in csv.DictReader(f)}
        self.images, self.photos, self.path = [], [], None
        root.title('二维码光照补偿与结构选图')
        root.geometry('1120x720');root.minsize(980, 680)
        root.option_add('*Font', ('Microsoft YaHei', 10))
        frame = ttk.Frame(root, padding=14);frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='二维码光照补偿与结构选图', font=('Microsoft YaHei', 17, 'bold')).pack(anchor='w')
        toolbar = ttk.Frame(frame);toolbar.pack(fill='x', pady=(12,8))
        ttk.Button(toolbar, text='打开图片', command=self.open_file).pack(side='left', padx=(0,8))
        for label,key in [('恢复样例','rescued'),('选错样例','harmed'),('仍失败样例','failed')]:
            ttk.Button(toolbar, text=label, command=lambda k=key:self.load_case(k)).pack(side='left', padx=(0,8))
        ttk.Button(toolbar, text='保存对比图', command=self.save).pack(side='left')
        self.file_text = tk.StringVar(value='')
        ttk.Label(frame, textvariable=self.file_text, wraplength=1000).pack(anchor='w', pady=(0,8))
        middle = ttk.Frame(frame);middle.pack(fill='both', expand=True)
        self.left_title = ttk.Label(middle, text='原始输入');self.left_title.grid(row=0,column=0,sticky='w')
        self.right_title = ttk.Label(middle, text='候选预览');self.right_title.grid(row=0,column=1,sticky='w')
        self.left = ttk.Label(middle, anchor='center');self.left.grid(row=1,column=0,sticky='nsew',padx=(0,10))
        self.right = ttk.Label(middle, anchor='center');self.right.grid(row=1,column=1,sticky='nsew',padx=(0,10))
        side = ttk.Frame(middle);side.grid(row=0,column=2,rowspan=2,sticky='nsew')
        ttk.Label(side,text='点击候选可查看图像',font=('Microsoft YaHei',10,'bold')).pack(anchor='w',pady=(0,8))
        self.table = ttk.Treeview(side,columns=('name','score','chosen','record'),show='headings',height=5,selectmode='browse')
        for name,label,width in [('name','候选',80),('score','评分',60),('chosen','选中',40),('record','测试记录',65)]:
            self.table.heading(name,text=label);self.table.column(name,width=width,anchor='center')
        self.table.pack(fill='x')
        self.table.bind('<<TreeviewSelect>>',self.preview)
        ttk.Label(side,text='分数不是正确概率。\n记录列只显示已评测样例的结果。\n切换预览不改变自动输出。',wraplength=245).pack(anchor='w',pady=12)
        self.choice_text = tk.StringVar(value='')
        ttk.Label(side,textvariable=self.choice_text,wraplength=230,font=('Microsoft YaHei',11,'bold')).pack(anchor='w')
        middle.columnconfigure(0,weight=1);middle.columnconfigure(1,weight=1);middle.columnconfigure(2,weight=0)
        middle.rowconfigure(1,weight=1)
        self.output = tk.StringVar(value='')
        ttk.Label(frame,textvariable=self.output,wraplength=1050,justify='left').pack(fill='x',pady=(12,8))
        ttk.Label(frame,text='样例取自已完成的测试记录；真实照片尚未做系统验证。',foreground='#555555').pack(anchor='w')

    def photo(self, gray):
        im=Image.fromarray(gray)
        scale=min(350/im.width,390/im.height)
        im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.NEAREST)
        return ImageTk.PhotoImage(im,master=self.root)

    def load(self,path):
        gray=read_image(path)
        self.path=Path(path).resolve()
        candidates, scores = score_candidates(gray, self.p)
        self.images = list(candidates.values())
        self.scores = list(scores.values())
        self.selected=int(np.argmax(self.scores))
        self.photos=[self.photo(im) for im in self.images]
        self.left.configure(image=self.photos[0])
        record=self.records.get(str(self.path))
        for item in self.table.get_children():self.table.delete(item)
        for i,label in enumerate(LABELS):
            known=self.evaluated.get((record['image'],METHODS[i])) if record else None
            status='—' if known is None else '正确' if known else '失败'
            self.table.insert('', 'end', iid=str(i), values=(label,f'{self.scores[i]:.4f}','是' if i==self.selected else '',status))
        self.table.selection_set(str(self.selected));self.preview()
        self.file_text.set(str(self.path))
        self.choice_text.set(f'自动输出：{LABELS[self.selected]}')
        self.direct=decode(gray);self.answer=decode(self.images[self.selected])
        text=f'直接解码：{self.direct or "未读出文本"}\n自动输出解码：{self.answer or "未读出文本"}'
        if record:
            self.correct=self.answer==record['payload']
            text+=f'\n样例真值：{record["payload"]}；自动输出{"正确" if self.correct else "失败"}'
        else:
            self.correct=None
            text+='\n自选图片没有提供真值，以上仅显示解码文本。'
        self.output.set(text)
        return self.answer

    def preview(self,event=None):
        chosen=self.table.selection()
        if not chosen or not self.images:return
        index=int(chosen[0]);self.right.configure(image=self.photos[index])
        self.right_title.configure(text='候选预览：'+LABELS[index])

    def open_file(self):
        path=filedialog.askopenfilename(title='选择裁剪、方向正确的单个二维码',filetypes=[('图像','*.png *.jpg *.jpeg *.bmp *.tif *.tiff'),('所有文件','*.*')])
        if path:
            try:self.load(path)
            except (ValueError,OSError) as e:messagebox.showerror('无法读取',str(e))

    def load_case(self,key):
        cases=self.case_index[key]
        if cases:self.load(ROOT/cases[0])

    def save(self):
        if not self.images:return
        path=filedialog.asksaveasfilename(title='保存原图与自动输出',defaultextension='.png',initialfile='对比图.png',filetypes=[('PNG','*.png')])
        if path:
            gap=np.full((self.images[0].shape[0],16),255,np.uint8)
            write_image(path,np.hstack([self.images[0],gap,self.images[self.selected]]))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    root=tk.Tk()
    if args.self_test:root.withdraw()
    app=Demo(root);app.load_case('rescued')
    if args.self_test:
        assert app.correct and len(app.table.get_children())==4
        app.load_case('harmed');assert app.correct is False
        app.load_case('failed');assert app.correct is False
        root.update_idletasks();root.destroy();print('Demo widget, selection and three case categories passed.')
    else:root.mainloop()
