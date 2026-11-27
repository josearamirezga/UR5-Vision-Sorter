"""Single-window guided controller. Offline by default; live listeners/camera need an explicit action."""
from __future__ import annotations
import base64,copy,json,queue,threading,time
from datetime import datetime,timezone
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
import cv2
from .config import ROOT,load,project_path,save_json
from .camera import Camera
from .neural import NeuralClassifier
from .vision import Classifier,Status,build_model,signature,check_model
from .sequence import load_manifest
from .pose_visit import PATHS
from .control import ControlServer,Command,State,Engine
from .control_sim import SimulatedRobot,SyntheticSource
from .service import Inspector,Server,write_image
from .scene import annotated_preview,figure

METHODS = {"Classic vision": "classic", "Neural network": "neural"}

class Application:
    operator=False
    manifest_loader=staticmethod(load_manifest)
    server_type=ControlServer
    simulator_type=SimulatedRobot
    def __init__(self,window,config_path="config.json",live=False,method="classic"):
        self.window=window;self.config_path=config_path;self.config=load(config_path)
        self.manifest=self.manifest_loader();self.live=live;self.events=queue.Queue();self.closing=False
        self.source=None;self.camera=None;self.controller=None;self.server=None;self.simulator=None
        self.inspector=None;self.classifier=Classifier(self.config);self.starting=False;self.highlighted_step=0;self.was_connected=False;self.last_frame=None;self.snapshot=None;self.viewer_busy=False
        self.pending_start = None
        self.last_request = 0
        self.method = tk.StringVar(value=next(label for label, key in METHODS.items() if key == method))
        self.offline_source=SyntheticSource();self.offline_source.kind="batch"
        self.sim_discard=tk.BooleanVar(value=False)
        host = self.config["network"]["host"]
        self.host=tk.StringVar(value="192.168.10.1" if live and host in ("127.0.0.1", "localhost") else host)
        self.shape=tk.StringVar(value="batch (6+6)");self.status=tk.StringVar(value="Choose a classifier and connect the PC." if live else "Starting simulation…")
        self.details=tk.StringVar(value="Select a step to see its prerequisites.")
        self.saturation=tk.IntVar(value=self.config["vision"]["hsv_low"][1])
        self.brightness=tk.IntVar(value=self.config["vision"]["hsv_low"][2]);self.dark=tk.IntVar(value=self.config["vision"]["dark_value_max"])
        self.kernel=tk.IntVar(value=self.config["vision"]["morph_kernel"])
        self.show_proposed=tk.BooleanVar(value=False)
        self._build()
        self.window.protocol("WM_DELETE_WINDOW",self.close)
        self.window.after(100,self.tick)
        if not live:self.window.after(150,self.start)
    def _build(self):
        w=self.window;w.title("UR5 Vision | Guided setup");w.geometry(f"{min(1360,w.winfo_screenwidth()-48)}x{min(850,w.winfo_screenheight()-90)}");w.minsize(900,580)
        style=ttk.Style();style.theme_use("clam")
        style.configure("Title.TLabel",font=("Segoe UI",18,"bold"))
        style.configure("TButton",padding=(9,6));style.configure("TLabel",font=("Segoe UI",10))
        style.configure("Batch.TButton",font=("Segoe UI",11,"bold"),foreground="white",background="#24564d")
        style.map("Batch.TButton",background=[("disabled","#626e6c"),("active","#173e38")])
        top=ttk.Frame(w,padding=12);top.pack(fill="x")
        ttk.Label(top,text="UR5 shape sorter",style="Title.TLabel").pack(side="left")
        self.mode_label=ttk.Label(top,text="LIVE - LISTENERS OFF" if self.live else "OFFLINE SIMULATION - NO HARDWARE",foreground="#a43b26")
        self.mode_label.pack(side="left",padx=22)
        tk.Button(top,text="STOP MOTION",font=("Segoe UI",12,"bold"),bg="#b82d3c",fg="white",
                  command=lambda:self.send(Command.STOP)).pack(side="right")
        ttk.Label(w,text="PC Stop is an operational stop. Use the physical emergency stop for emergencies.",
                  foreground="#823044",padding=(14,0,0,8)).pack(anchor="w")
        bar=ttk.Frame(w,padding=(12,0,12,8));bar.pack(fill="x")
        ttk.Label(bar,text="Classifier").pack(side="left")
        self.method_picker=ttk.Combobox(bar,textvariable=self.method,values=tuple(METHODS),state="readonly",width=15)
        self.method_picker.pack(side="left",padx=(6,16))
        self.method_picker.bind("<<ComboboxSelected>>",self.change_method)
        if self.live:
            ttk.Label(bar,text="PC Ethernet address").pack(side="left")
            self.host_entry=ttk.Entry(bar,textvariable=self.host,width=16)
            self.host_entry.pack(side="left",padx=6)
        self.start_button=ttk.Button(bar,text="Connect PC" if self.live else "Restart simulation",command=self.start)
        self.start_button.pack(side="left")
        ttk.Label(w,textvariable=self.status,relief="sunken",padding=8,wraplength=1400).pack(fill="x",side="bottom")
        main=ttk.Panedwindow(w,orient="horizontal");main.pack(fill="both",expand=True,padx=12,pady=4)
        left=ttk.Frame(main,padding=8);right=ttk.Notebook(main);main.add(left,weight=1);main.add(right,weight=3)
        self._build_run_controls(left)
        camera_tab=ttk.Frame(right,padding=8);right.add(camera_tab,text="Inspection")
        tuning=ttk.Frame(right,padding=14);right.add(tuning,text="Vision settings")
        ttk.Label(tuning,text="Silhouette preview",font=("Segoe UI",11,"bold")).pack(anchor="w",pady=(14,4))
        ttk.Checkbutton(tuning,text="Preview proposed colour + dark preset",variable=self.show_proposed).pack(anchor="w")
        for label,var,maximum in (("Colour saturation minimum",self.saturation,255),("Colour brightness minimum",self.brightness,255),
                                  ("Dark object brightness maximum",self.dark,100),("Morphology size (odd)",self.kernel,15)):
            row=ttk.Frame(tuning);row.pack(fill="x")
            ttk.Label(row,text=label,width=30).pack(side="left")
            ttk.Label(row,textvariable=var,width=3).pack(side="right")
            tk.Scale(row,from_=0,to=maximum,orient="horizontal",variable=var,length=110,width=10,sliderlength=16,showvalue=False,highlightthickness=0).pack(side="right")
        settings=ttk.Frame(tuning);settings.pack(fill="x",pady=5)
        ttk.Button(settings,text="Select ROI",command=self.roi).pack(side="left",padx=2)
        ttk.Button(settings,text="Activate preview settings",command=self.apply).pack(side="left",padx=2)
        samples=ttk.Frame(tuning);samples.pack(fill="x",pady=3)
        for label in ("cylinder","cube"):
            ttk.Button(samples,text="Save "+label,command=lambda s=label:self.capture_sample(s)).pack(side="left",padx=2)
        ttk.Button(samples,text="Calibrate classic vision",command=self.calibrate).pack(side="left",padx=2)
        self.image_label=ttk.Label(camera_tab,text="Camera view",anchor="center");self.image_label.pack(fill="both",expand=True)
        self.mask_label=ttk.Label(camera_tab,text="Binary silhouette");self.mask_label.pack(pady=6)
        self.measure_label=ttk.Label(camera_tab,text="",wraplength=850);self.measure_label.pack(fill="x",pady=5)
        camera_actions=ttk.Frame(camera_tab);camera_actions.pack(fill="x")
        if not self.operator:
            self.inspect_button=ttk.Button(camera_actions,text="Inspect once at PicturePoint",state="disabled",command=lambda:self.send(Command.INSPECT))
            self.inspect_button.pack(side="left")
        if not self.live:
            ttk.Button(camera_actions,text="Open reference photo",command=self.open_photo).pack(side="left",padx=5)
            selector=ttk.Combobox(camera_actions,textvariable=self.shape,values=("batch (6+6)","cylinder","cube","triangle","empty","multiple","clipped"),state="readonly",width=12)
            selector.pack(side="left");selector.bind("<<ComboboxSelected>>",self.change_shape)
            if not self.operator:
                ttk.Checkbutton(camera_tab,text="SIMULATION ONLY: pretend discard has been taught",variable=self.sim_discard,command=self.change_discard).pack(anchor="w",pady=5)
        scene_tab=ttk.Frame(right);right.add(scene_tab,text="Offline 3D routes")
        def show_routes(event):
            if event.widget.select() == str(scene_tab) and not scene_tab.winfo_children():
                self._build_scene(scene_tab)
        right.bind("<<NotebookTabChanged>>",show_routes)

    def _build_run_controls(self,left):
        self.action_buttons=[]
        self.route_buttons=[]
        for title,op,arg in (("Start 12-object batch",Command.MODE,1),("Camera check",Command.CAMERA,0),("Guided steps",Command.MODE,0)):
            button=ttk.Button(left,text=title,command=lambda o=op,a=arg:self.begin_route(o,a),
                              style="Batch.TButton" if arg==1 else "TButton",state="disabled")
            button.pack(fill="x",pady=(0,4))
            self.route_buttons.append(button)
        self.run_tabs=ttk.Notebook(left);self.run_tabs.pack(fill="both",expand=True,pady=(8,0))
        batch=ttk.Frame(self.run_tabs,padding=14)
        steps=ttk.Frame(self.run_tabs,padding=4)
        self.run_tabs.add(batch,text="Batch progress");self.run_tabs.add(steps,text="Taught steps")
        self.completed=tk.StringVar(value="0 of 12 sorted")
        ttk.Label(batch,textvariable=self.completed,font=("Segoe UI",17,"bold")).pack(anchor="w")
        self.progress=ttk.Progressbar(batch,maximum=12)
        self.progress.pack(fill="x",pady=(8,14))
        self.counts=tk.StringVar(value="Cylinders   0 / 6      Cubes   0 / 6")
        ttk.Label(batch,textvariable=self.counts).pack(anchor="w")
        ttk.Separator(batch).pack(fill="x",pady=14)
        self.last_result=tk.StringVar(value="Awaiting first inspection")
        ttk.Label(batch,text="Last robot inspection").pack(anchor="w")
        ttk.Label(batch,textvariable=self.last_result,font=("Segoe UI",12,"bold")).pack(anchor="w",pady=(3,0))
        treeframe=ttk.Frame(steps);treeframe.pack(fill="both",expand=True)
        self.tree=ttk.Treeview(treeframe,columns=("id","name","type"),show="headings",height=9,selectmode="browse")
        for name,width in (("id",35),("name",240),("type",65)):
            self.tree.heading(name,text=name.upper());self.tree.column(name,width=width,stretch=name=="name")
        scroll=ttk.Scrollbar(treeframe,orient="vertical",command=self.tree.yview);self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        self.tree.pack(side="left",fill="both",expand=True)
        for a in self.manifest["actions"]:
            self.tree.insert("","end",iid=str(a["id"]),values=(a["id"],a["name"],a["kind"]))
        self.tree.tag_configure("current",background="#d8eadc",font=("Segoe UI",9,"bold"))
        self.tree.bind("<<TreeviewSelect>>",self.select)
        ttk.Label(steps,textvariable=self.details,wraplength=370).pack(fill="x",pady=6)
        controls=ttk.Frame(steps);controls.pack(fill="x")
        for column in range(3):controls.columnconfigure(column,weight=1)
        for text,op in (("Previous",Command.PREVIOUS),("Next",Command.NEXT),("Go to selected",Command.GOTO),("Done",Command.DONE)):
            b=ttk.Button(controls,text=text,state="disabled",command=lambda o=op:self.send(o))
            index=len(self.action_buttons)
            b.grid(row=index//3,column=index%3,padx=2,pady=2,sticky="ew")
            self.action_buttons.append(b)
            if op==Command.NEXT:self.next_button=b
        self.skip_button=ttk.Button(controls,text="Skip to selected",state="disabled",command=lambda:self.send(Command.VISIT))
        self.skip_button.grid(row=1,column=1,columnspan=2,padx=2,pady=2,sticky="ew")
        self.visit_hint=tk.StringVar()
        ttk.Label(steps,textvariable=self.visit_hint,wraplength=400).pack(fill="x")
    def _build_scene(self,scene_tab):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk
        self.figure=figure(self.manifest)
        self.canvas=FigureCanvasTkAgg(self.figure,master=scene_tab);self.canvas.get_tk_widget().pack(fill="both",expand=True)
        NavigationToolbar2Tk(self.canvas,scene_tab).update()
        ttk.Label(scene_tab,text="Rotate with the mouse. Joint paths are schematic; discard is disabled on the real robot.",padding=8).pack()
    def select(self,event=None):
        ids=self.tree.selection()
        if ids:
            a=self.manifest["actions"][int(ids[0])-1]
            self.details.set(f"{a['id']:02} / {a['name']}\n{a['kind'].upper()}"+
                             (" - requires confirmation" if a["barrier"] else "")+
                             (" - preview only; teach before enabling" if a.get("preview_only") else ""))
    def _stop_services(self):
        if self.controller:self.controller.stop()
        if self.simulator:self.simulator.stop()
        if self.server:self.server.stop()
        if self.camera:self.camera.__exit__(None,None,None)
        for worker in (getattr(self.controller,"thread",None),getattr(self.simulator,"thread",None),getattr(self,"vision_thread",None)):
            if worker and worker.is_alive():worker.join(2)
        self.controller=self.simulator=self.server=self.camera=self.source=None
    def start(self):
        if self.starting:return
        self.pending_start=None
        self.starting=True
        if self.live and self.controller:
            messagebox.showinfo("Already started","Close this window to stop the existing session before changing the address.");self.starting=False;return
        self._stop_services()
        self.status.set("Starting PC services...")
        selected_host=self.host.get();simulate_discard=self.sim_discard.get()
        neural = METHODS[self.method.get()] == "neural"
        self.method_picker.configure(state="disabled")
        def worker():
            try:
                c=copy.deepcopy(self.config)
                if not self.live:
                    c["network"].update(host="127.0.0.1",port=0);c["control"].update(host="127.0.0.1",port=0)
                    c["storage"]["runs"]="outputs/control_simulation/inspections"
                    from .demo import calibration_images
                    c["camera"].update(width=480,height=360)
                    c["vision"]["roi"]=None
                    self.classifier=NeuralClassifier(c) if neural else Classifier(c,build_model(c,calibration_images(),demo=True))
                    self.source=self.offline_source
                else:
                    if selected_host in ("127.0.0.1","localhost","0.0.0.0",""):
                        raise ValueError("Enter this PC's robot-facing Ethernet address before starting live services.")
                    c["network"]["host"]=selected_host;c["control"]["host"]=selected_host
                    if not c["camera"]["confirmed"]:raise ValueError("Confirm camera 0 in preview first.")
                    self.classifier=NeuralClassifier(c) if neural else Classifier(c)
                    if self.classifier.model and self.classifier.model.get("demo"):
                        raise ValueError("Synthetic calibration is refused for live operation")
                    self.camera=Camera(c["camera"]);self.camera.__enter__();self.camera.wait_ready();self.source=self.camera
                self.inspector=Inspector(c,self.source,self.classifier)
                self.server=Server(c,self.inspector)
                self.vision_thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.vision_thread.start()
                if not self.server.ready.wait(3) or self.server.error:raise RuntimeError(self.server.error or "Vision listener timeout")
                self.controller=self.server_type(c["control"]["host"],c["control"]["port"],self.manifest["build_id"],lambda s:self.events.put(("snapshot",s)),
                    legacy_build_id=self.manifest.get("legacy_build_id"),
                    audit_path="outputs/control_sessions/"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")+".jsonl")
                self.controller.start()
                if not self.live:
                    self.simulator=self.simulator_type(self.manifest,self.controller.address,self.server.address,discard=simulate_discard)
                    self.offline_source.part_number=lambda:self.simulator.engine.s.fed if self.simulator else 1
                    self.simulator.start()
                message = ("PC listeners ready. Waiting for the UR5 program to connect." if self.live
                           else "PC ready. Choose Batch progress or Taught steps.")
                self.events.put(("status", message))
            except Exception as exc:
                self.events.put(("error",str(exc)));self._stop_services()
            finally:self.starting=False
        threading.Thread(target=worker,daemon=True).start()
    def change_method(self,event=None):
        if not self.live and self.controller and self.route_ready():
            self.start()  # Rebuild the idle simulator with the selected classifier.

    def route_ready(self):
        ctrl=self.controller
        return bool(ctrl and ctrl.connected and not self.starting and not ctrl.action_pending
                    and self.pending_start is None and ctrl.latest.sequence > 0
                    and ctrl.latest.step == 0 and ctrl.latest.state in (State.READY,State.REJECTED))

    def begin_route(self,op,arg):
        if not self.route_ready():return
        ctrl=self.controller
        client=ctrl.client
        automatic=op==Command.MODE and arg==1
        try:
            if automatic:
                check_model(self.classifier,allow_demo=not self.live)
            if self.live:
                route="Start 12-object batch" if automatic else ("Camera check" if op==Command.CAMERA else "Guided steps")
                action=("The automatic batch starts moving as soon as the robot accepts." if automatic
                        else "The route waits for Next before its first move.")
                prompt=(f"{self.method.get()}\n\nConfirm the taught initial pose, empty gripper, docked camera "
                        f"and reconciled pallets.\n\n{action}")
                if not messagebox.askokcancel(route,prompt,default="cancel"):return
            if not self.route_ready() or self.controller is not ctrl or ctrl.client is not client:return
            ctrl.send(Command.ARM,1)
            self.pending_start=(ctrl,client,op,arg,time.monotonic()+2)
        except (ValueError,OSError,RuntimeError) as exc:
            self.status.set(str(exc))

    def advance_start(self):
        if self.pending_start is None:return
        ctrl,client,op,arg,deadline=self.pending_start
        state=ctrl.latest
        if (time.monotonic() >= deadline or self.controller is not ctrl or not ctrl.connected or
                ctrl.client is not client or state.step or state.state in (State.STOPPED, State.FAULT, State.FINISHED)):
            self.pending_start=None
            self.status.set("Start cancelled. Check robot status and choose the route again.")
        elif not ctrl.action_pending and ctrl.active_sequence and state.sequence>=ctrl.active_sequence:
            self.pending_start=None
            if state.state==State.READY and state.reason==0:
                try:
                    ctrl.send(op,arg)
                    self.run_tabs.select(0 if op==Command.MODE and arg==1 else 1)
                except (ValueError,OSError,RuntimeError) as exc:self.status.set(str(exc))
            else:self.status.set("Robot declined the initial state confirmation.")
    def request_visit(self):
        ctrl=self.controller
        ids=self.tree.selection()
        if not ids:raise ValueError("Select a taught movement in the list.")
        target=int(ids[0]);client=ctrl.client;s=ctrl.latest
        path=PATHS.get((s.visit_group,target))
        if not path or s.visit or ctrl.action_pending or not ctrl.connected:
            raise ValueError("This pose has no inspection route from the current step.")
        names=[self.manifest["actions"][i-1]["name"] for i in path]
        if self.live:
            prompt=("Visit " + " → ".join(names) + "?\n\n"
                    "Confirm clearance for the tool, any held part, and the return path. "
                    "The arm will hold at the selected pose. Next retraces the route.")
            if not messagebox.askokcancel("Skip to selected",prompt,default="cancel"):return
        current=ctrl.latest
        if (self.controller is not ctrl or not ctrl.connected or ctrl.client is not client
                or ctrl.action_pending or self.tree.selection()!=ids
                or any(getattr(current,k)!=getattr(s,k) for k in
                       ("visit_group","step","last","load","shape","request_id","fed","cube","cylinder","visit","state"))):
            raise ValueError("Robot state or selection changed. Select the pose again.")
        ctrl.send(Command.VISIT,target)

    def send(self,op,arg=0):
        if op in (Command.MODE,Command.CAMERA):
            self.begin_route(op,arg)
            return
        if op==Command.STOP:self.pending_start=None
        try:
            if not self.controller:raise ConnectionError("Start the PC services first")
            if op==Command.VISIT:
                self.request_visit();return
            if op==Command.NEXT and self.snapshot and self.snapshot.visit:
                self.controller.send(Command.RETURN_VISIT,self.snapshot.visit);return
            if op==Command.GOTO:
                ids=self.tree.selection()
                if not ids:raise ValueError("Select a step first")
                arg=int(ids[0])
                e=Engine(self.manifest);e.mode=2 if self.snapshot and self.snapshot.fed==0 and self.snapshot.step>=23 else 0;e.s.step=self.snapshot.step if self.snapshot else 0
                e.route=(self.snapshot.shape if self.snapshot.shape in (1,2) else 3) if self.snapshot and self.snapshot.step>28 else 0
                if not e._reachable(arg):raise ValueError("This step is not reachable from the current confirmed state/class.")
                names=[];step=e.s.step
                for _ in range(58):
                    a=self.manifest["actions"][step-1]
                    names.append(f"{step:02} {a['name']}"+(" [confirm]" if a["barrier"] else ""))
                    if step==arg:break
                    step=e.next_id(step)
                if not messagebox.askokcancel("Follow prerequisites","Follow this route? Grip/release and decision checkpoints pause for Next.\n\n"+"\n".join(names)):return
            if op==Command.DONE and not messagebox.askokcancel("Finish safely","Return the camera through its dock route, or finish through a permitted exit. A held object will not be released arbitrarily."):return
            self.controller.send(op,arg)
        except (ValueError,OSError,RuntimeError) as exc:self.status.set(str(exc))
    def change_discard(self):
        if self.simulator:self.simulator.engine.discard_allowed=self.sim_discard.get()
    def change_shape(self,event=None):
        self.offline_source.kind="batch" if self.shape.get().startswith("batch") else self.shape.get();self.offline_source.frame=None
    def open_photo(self):
        path=filedialog.askopenfilename(initialdir=ROOT/"reference/pendant_export_2026-11-17/photos",filetypes=[("Images","*.jpg *.png *.bmp")])
        if path:
            image=cv2.imread(path)
            if image is None:messagebox.showerror("Image","Cannot read this image")
            else:
                # The simulator uses a 480 x 360 camera. Preserve the photo's aspect for both classifiers.
                height,width=image.shape[:2]
                scale=min(480/width,360/height)
                width,height=max(1,round(width*scale)),max(1,round(height*scale))
                small=cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
                left,top=(480-width)//2,(360-height)//2
                self.offline_source.frame=cv2.copyMakeBorder(small,top,360-height-top,left,480-width-left,
                                                              cv2.BORDER_CONSTANT,value=(128,128,128))
    def preview_settings(self):
        c=copy.deepcopy(self.config)
        if self.show_proposed.get():
            c["vision"].update(mode="hsv_or_dark",dark_value_max=self.dark.get(),fill_holes=True,
                              morph_kernel=max(1,self.kernel.get()//2*2+1))
            c["vision"]["hsv_low"][1]=self.saturation.get();c["vision"]["hsv_low"][2]=self.brightness.get()
        return c
    def can_edit(self):
        return not self.controller or not self.controller.connected or bool(self.snapshot and (self.snapshot.step==56 or self.snapshot.state in (2,4,5)))
    def apply(self):
        if not self.live:
            self.status.set("Offline preset preview only. Active production config is unchanged.");return
        if not self.can_edit():
            messagebox.showwarning("Settings locked","Use Camera check at PicturePoint, or stop the session before changing settings.");return
        self.config=self.preview_settings();save_json(project_path(self.config_path),self.config)
        if self.classifier.method=="neural":
            self.classifier=NeuralClassifier(self.config,self.classifier.network)
        else:
            self.classifier=Classifier(self.config)
        if self.inspector:self.inspector.classifier=self.classifier
        self.status.set("Silhouette settings saved for the neural network." if self.classifier.method=="neural" else
                        "Settings saved. Sorting uses the configured shape thresholds." if self.classifier.uses_configured_geometry
                        else "Settings saved. Matching fresh calibration is required.")
    def roi(self):
        if not self.can_edit() or self.last_frame is None:return
        selected=cv2.selectROI("Inspection ROI - ENTER accepts / ESC cancels",self.last_frame,False,False)
        cv2.destroyWindow("Inspection ROI - ENTER accepts / ESC cancels")
        if selected[2] and selected[3]:
            self.config["vision"]["roi"]=list(map(int,selected))
            self.status.set("ROI selected for preview. Activate settings to save it.")
    def capture_sample(self,label):
        if not self.live:
            self.status.set("Synthetic samples cannot become production calibration.");return
        if not self.can_edit() or self.last_frame is None:return
        c=self.preview_settings()
        if signature(c["vision"])!=signature(load(self.config_path)["vision"]):
            messagebox.showwarning("Activate settings","Activate the preview settings before saving calibration samples.");return
        result=Classifier(c,model={}).extract(self.last_frame)
        if result.status!=Status.OK:
            self.status.set("Sample refused: "+result.reason);return
        folder=project_path(c["storage"]["samples"])/label;folder.mkdir(parents=True,exist_ok=True)
        name=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        write_image(folder/(name+".png"),self.last_frame)
        save_json(folder/(name+".json"),{"label":label,"camera":c["camera"],"segmentation":signature(c["vision"])})
        self.status.set("Saved "+label+" sample")
    def calibrate(self):
        if self.classifier.method=="neural":
            self.status.set("Classic calibration is available in Classic vision mode.");return
        if not self.live or not self.can_edit():
            self.status.set("Use live Camera check with fresh real samples to calibrate.");return
        def worker():
            try:
                from .__main__ import main
                main(["--config",self.config_path,"calibrate"])
                self.classifier=Classifier(self.config);self.inspector.classifier=self.classifier
                self.events.put(("status","Calibration saved. Independent validation is still required."))
            except Exception as exc:self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()
    def _preview(self):
        self.viewer_busy=True
        def worker():
            try:
                image=self.source.capture(time.monotonic(),.9);self.events.put(("frame",image))
            except Exception as exc:self.events.put(("status","Camera: "+str(exc)))
            finally:self.viewer_busy=False
        threading.Thread(target=worker,daemon=True).start()
    def photo(self,image,max_w,max_h):
        scale=min(max_w/image.shape[1],max_h/image.shape[0],1)
        small=cv2.resize(image,(max(1,int(image.shape[1]*scale)),max(1,int(image.shape[0]*scale))))
        data=cv2.imencode(".png",small)[1]
        return tk.PhotoImage(data=base64.b64encode(data).decode())
    def _update_listener_banner(self, connected):
        if not self.live:
            return
        services = (self.server, self.controller)
        listening = [
            bool(service and service.address and service.ready.is_set()
                 and not service.error and not service.stop_event.is_set())
            for service in services
        ]
        if all(listening):
            state = "ROBOT CONNECTED" if connected else "WAITING FOR UR5"
            text, color = "LIVE - LISTENERS ON | " + state, "#28623d"
        elif self.starting:
            text, color = "LIVE - STARTING LISTENERS", "#81570f"
        elif any(listening):
            missing = "control" if listening[0] else "vision"
            text, color = f"LIVE - {missing.upper()} LISTENER OFF", "#a43b26"
        else:
            text, color = "LIVE - LISTENERS OFF", "#a43b26"
        self.mode_label.configure(text=text, foreground=color)

    def tick(self):
        if self.closing:return
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=="snapshot":
                    self.snapshot=value
                    state=State(value.state).name
                    reasons={0:"",1:"Action is still running",2:"Invalid initial confirmation",3:"Mode refused. At step 00, choose a route and confirm its initial state. If refused, check vs_motion_commissioned on the pendant. An active mode must finish before selecting another.",4:"Invalid mode",5:"Automatic mode is not commissioned",6:"Camera return state requires pendant recovery",7:"Object held: finish placement or recover on pendant",8:"Previous cannot undo this action",9:"Camera must be held at PicturePoint",10:"Target is outside the current approved route",11:"Unknown command",12:"Source pallet exhausted",13:"Teach and commission the discard route",14:"Destination pallet is full",15:"Counter reconciliation required",16:"Missing confirmed route",17:"No pose visit from this state",18:"Visit return missed its saved joint position; pendant recovery required",106:"Inspection response timed out",120:"Request IDs exhausted",121:"Vision request send failed",122:"Stale inspection reply",123:"Malformed inspection result",130:"Sensor/belt stop timed out",140:"Invalid control frame",141:"Partial control frame",142:"PC heartbeat lost",143:"Control connection lost"}
                    issue=reasons.get(value.reason,"Inspection fault; check saved audit" if 101<=value.reason<=109 else "Check robot program")
                    if value.state == State.READY and value.step == 0:
                        issue = "Select a batch, camera check or guided route."
                    elif value.state == State.READY and value.step == 23:
                        issue = "Next moves the arm to CamPickAppr."
                    if value.visit and value.state==State.READY:
                        issue=f"Holding at {self.manifest['actions'][value.visit-1]['name']}. Next returns to the departure pose."
                    decision={0:"UNKNOWN",1:"CYLINDER",2:"CUBE"}[value.shape]
                    load_name={0:"empty",1:"object",2:"camera"}[value.load]
                    completed=value.cylinder+value.cube+value.discard
                    self.completed.set(f"{completed} of 12 sorted")
                    self.progress.configure(value=completed)
                    self.counts.set(f"Cylinders   {value.cylinder} / 6      Cubes   {value.cube} / 6")
                    if value.request_id==0:self.last_result.set("Awaiting first inspection")
                    elif value.request_id!=self.last_request or value.shape:
                        self.last_result.set(f"{decision.title()}  ·  Request {value.request_id}")
                    self.last_request=value.request_id
                    self.status.set(f"{state} | Step {value.step:02} | Gripper {load_name} | Fed {value.fed}/12 | Discarded {value.discard} | DI0 {value.sensor} / belt {value.belt}   {issue}")
                    if value.step!=self.highlighted_step:
                        if self.highlighted_step and self.tree.exists(str(self.highlighted_step)):
                            self.tree.item(str(self.highlighted_step),tags=())
                        if value.step and self.tree.exists(str(value.step)):
                            self.tree.item(str(value.step),tags=("current",));self.tree.see(str(value.step))
                        self.highlighted_step=value.step
                elif kind=="frame":
                    self._render_frame(value)
                elif kind=="error":self.status.set(value);messagebox.showerror("Setup",value)
                else:self.status.set(value)
        except queue.Empty:pass
        connected=bool(self.controller and self.controller.connected)
        self._update_listener_banner(connected)
        if self.controller and self.controller.events:
            self.status.set(self.controller.events.popleft())
        if self.was_connected and not connected:
            self.status.set("Control disconnected. No automatic reconnection/resume; reconcile on the pendant.")
        self.was_connected=connected
        pending=bool(getattr(self.controller,"action_pending",False))
        enabled=connected and not pending and not (self.snapshot and self.snapshot.state in (1,2,4,5))
        self.advance_start()
        idle=self.route_ready()
        for button in self.route_buttons:button.configure(state="normal" if idle else "disabled")
        selected=enabled and self.snapshot and self.snapshot.step!=0 and self.pending_start is None
        visit=self.snapshot.visit if self.snapshot else 0
        held=bool(visit and selected and self.snapshot.state==State.READY)
        for b in self.action_buttons:b.configure(state="normal" if selected and not visit else "disabled")
        self.next_button.configure(text="Next · Return" if visit else "Next",
                                   state="normal" if held or (selected and not visit) else "disabled")
        current=self.controller.latest if connected else None
        group=current.visit_group if current else 0
        ids=self.tree.selection()
        can_visit=selected and not visit and ids and (group,int(ids[0])) in PATHS
        self.skip_button.configure(state="normal" if can_visit else "disabled")
        if held:hint="Next returns to the departure pose. Press Next again there to resume."
        elif connected and self.controller.peer_build!=self.controller.build_id:
            hint="Skip to selected requires the PoseVisit pendant program."
        elif group:
            targets=sorted(t for g,t in PATHS if g==group)
            hint="Poses available for a visit: "+", ".join(f"{i:02}" for i in targets)
        else:hint="Pose visits are available at taught movement steps in a manual route."
        self.visit_hint.set(hint)
        inspect=selected and not visit and self.snapshot.step==56 and self.snapshot.load==2
        self.inspect_button.configure(state="normal" if inspect else "disabled")
        locked=self.starting or (self.controller is not None and (self.live or not idle))
        self.method_picker.configure(state="disabled" if locked else "readonly")
        self.start_button.configure(state="disabled" if self.starting or (self.live and self.controller) else "normal")
        if self.live:self.host_entry.configure(state="disabled" if self.starting or self.controller else "normal")
        if self.source and not self.viewer_busy:self._preview()
        self.window.after(160,self.tick)
    def _render_frame(self,value):
        self.last_frame=value
        c=self.preview_settings()
        classifier=self.classifier
        if not self.live:
            c["vision"]["roi"]=None
            c["camera"].update(height=value.shape[0],width=value.shape[1])
        if (c["vision"]!=classifier.config["vision"] or
                (not self.live and classifier.method=="neural" and c["camera"]!=classifier.config["camera"])):
            classifier=(NeuralClassifier(c,classifier.network) if classifier.method=="neural"
                        else Classifier(c,model={}))
        display,mask,result=annotated_preview(value,c,classifier)
        self.display_photo=self.photo(display,920,max(150,min(360,self.window.winfo_height()-515)));self.image_label.configure(image=self.display_photo,text="")
        if mask is not None:
            self.mask_photo=self.photo(mask,300,max(80,min(120,self.window.winfo_height()//7)));self.mask_label.configure(image=self.mask_photo,text="")
        preview_message = result.reason
        if self.show_proposed.get():
            preview_message = "Preview settings only | " + preview_message
        if self.live and result.status == Status.NOT_CALIBRATED:
            preview_message = (
                "Shape preview only. Camera check can use the taught waypoints. "
                + result.reason
            )
        if mask is None:self.mask_label.configure(image="",text="Silhouette unavailable")
        if self.measure_label.cget("text") != preview_message:
            self.measure_label.configure(text=preview_message)

    def close(self):
        if self.live and self.controller and self.controller.connected:
            if not messagebox.askokcancel("Stop and close","Stop the robot and conveyor and close? Held objects/camera will not be released or returned automatically."):return
        self.closing=True;self._stop_services();self.window.destroy()

def run(config_path="config.json",live=False,method="classic",legacy=False):
    from .operator_gui import OperatorApplication
    window=tk.Tk()
    app_type=Application if legacy else OperatorApplication
    app_type(window,config_path,live,method)
    window.mainloop()
