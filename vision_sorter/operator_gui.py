"""Batch operation and empty-tool pose browsing in a single pendant session."""
import queue
import threading
from tkinter import ttk, messagebox
import tkinter as tk
from .gui import Application, METHODS
from .operator_control import OperatorServer, operator_manifest
from .operator_flow import Phase, Op
from .operator_routes import catalog
from .operator_sim import OperatorRobot
from .neural import NeuralClassifier
from .vision import Classifier, Status, check_model

IDLE=(Phase.IDLE, Phase.COMPLETE)
SWITCHABLE=(*IDLE, Phase.PAUSED, Phase.RETRY)


class OperatorApplication(Application):
    operator=True
    manifest_loader=staticmethod(operator_manifest)
    server_type=OperatorServer
    simulator_type=OperatorRobot

    def _build_run_controls(self,left):
        self.window.title("UR5 vision sorter")
        self.poses=catalog(self.manifest)
        if not self.live:
            self.start_button.configure(text="Connect simulator")
        self.previous_phase=None
        self.stop_dialog=None
        self.confirmed_session=None
        self.notice=tk.StringVar()
        self.run_tabs=ttk.Notebook(left)
        self.run_tabs.pack(fill="both",expand=True)
        batch=ttk.Frame(self.run_tabs,padding=10)
        steps=ttk.Frame(self.run_tabs,padding=6)
        self.run_tabs.add(batch,text="Batch progress")
        self.run_tabs.add(steps,text="Taught steps")
        self.completed=tk.StringVar(value="0 of 12 sorted")
        self.counts=tk.StringVar(value="Cylinders   0 / 6      Cubes   0 / 6")
        self.last_result=tk.StringVar(value="Awaiting first inspection")
        ttk.Label(batch,textvariable=self.completed,font=("Segoe UI",17,"bold")).pack(anchor="w")
        self.progress=ttk.Progressbar(batch,maximum=12)
        self.progress.pack(fill="x",pady=8)
        for var in (self.counts,self.last_result):
            ttk.Label(batch,textvariable=var).pack(anchor="w",pady=3)
        ttk.Separator(batch).pack(fill="x",pady=12)
        def button(parent,text,command,style="TButton"):
            b=ttk.Button(parent,text=text,command=command,state="disabled",style=style)
            b.pack(fill="x",pady=2)
            return b
        self.batch_button=button(batch,"Start 12-object batch",self.start_batch,"Batch.TButton")
        self.pause_button=button(batch,"Pause",self.pause_continue)
        self.end_button=button(batch,"Full cycle stop",self.end_batch)
        self.retry_button=ttk.Button(batch,text="Retry inspection",command=self.retry)
        self.retry_note=tk.StringVar()
        ttk.Label(batch,textvariable=self.retry_note,wraplength=320).pack(fill="x",pady=6)
        self.tree=ttk.Treeview(steps,columns=("pose",),show="headings",height=10,selectmode="browse")
        self.tree.heading("pose",text="Taught pose")
        scroll=ttk.Scrollbar(steps,orient="vertical",command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0,column=0,sticky="nsew")
        scroll.grid(row=0,column=1,sticky="ns")
        steps.rowconfigure(0,weight=1)
        steps.columnconfigure(0,weight=1)
        for i,p in enumerate(self.poses,1):
            self.tree.insert("","end",iid=str(i),values=(p.name,))
        self.tree.selection_set("1")
        self.tree.tag_configure("reached",background="#d8eadc")
        self.pose_status=tk.StringVar(value="Waiting for the robot")
        ttk.Label(steps,textvariable=self.pose_status,wraplength=330).grid(row=1,column=0,sticky="w",pady=6)
        nav=ttk.Frame(steps)
        nav.grid(row=2,column=0,sticky="ew")
        self.nav=[]
        for i,(label,offset) in enumerate((("Previous",-1),("Next",1),("Skip to selected",0))):
            b=ttk.Button(nav,text=label,command=lambda d=offset:self.visit(d),state="disabled")
            b.grid(row=0,column=i,sticky="ew")
            nav.columnconfigure(i,weight=1)
            self.nav.append(b)
        ttk.Label(left,textvariable=self.notice,wraplength=350).pack(fill="x",pady=4)

    def current(self):
        c=self.controller
        return c.latest if c and c.connected and c.latest.sequence else None

    def send(self,op,arg=0,client=None):
        try:
            if self.controller:
                self.controller.send(Op(op),arg,client=client)
            self.notice.set("")
        except (OSError,ValueError,RuntimeError) as exc:
            self.notice.set(str(exc))

    def can_edit(self):
        s=self.current()
        return (not self.starting and not self.stop_dialog
                and not getattr(self.controller,"action_pending",False)
                and (s is None or s.phase in SWITCHABLE))

    def calibrate(self):
        if not self.live or not self.inspector or not self.can_edit() or self.classifier.method!="classic":
            self.notice.set("Classic calibration is available with a live, idle or paused session.")
            return
        inspector=self.inspector
        previous=self.classifier
        def worker():
            try:
                from .__main__ import main
                main(["--config",self.config_path,"calibrate"])
                self.events.put(("calibrated",(inspector,previous,Classifier(self.config))))
            except Exception as exc:
                self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def change_method(self,event=None):
        if self.inspector is None:
            return
        old=self.inspector.classifier
        selected=METHODS[self.method.get()]
        if selected==old.method:
            return
        try:
            if not self.can_edit() or self.controller.action_pending or self.stop_dialog:
                raise ValueError("Pause the batch and wait for the robot acknowledgement.")
            c=self.inspector.config
            if selected=="neural":
                new=NeuralClassifier(c)
            elif self.live:
                new=Classifier(c)
            else:
                from .demo import calibration_images
                from .vision import build_model
                new=Classifier(c,build_model(c,calibration_images(),demo=True))
            check_model(new,allow_demo=not self.live)
            if not self.can_edit():
                raise ValueError("Robot state changed while loading the classifier.")
            self.classifier=new
            self.inspector.classifier=new
            self.notice.set("Classifier ready for the next capture.")
        except Exception as exc:
            self.method.set(next(name for name,key in METHODS.items() if key==old.method))
            self.notice.set("Classifier switch failed. "+str(exc))

    def start_batch(self):
        s=self.current()
        if s is None or s.phase not in IDLE:
            return
        client=self.controller.client
        try:
            check_model(self.classifier,allow_demo=not self.live)
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        if not messagebox.askokcancel("Start 12-object batch",
                "Confirm 12 source objects, six of each shape, empty destinations, empty gripper and docked camera. The arm will return from a visited pose through Home before feeding.",default="cancel"):
            return
        self.send(Op.START,1,client)

    def pause_continue(self):
        s=self.current()
        if s and s.phase in (Phase.RUNNING,Phase.PAUSED):
            self.send(Op.CONTINUE if s.phase==Phase.PAUSED else Op.PAUSE)

    def end_batch(self):
        s=self.current()
        if s and s.phase in (Phase.RUNNING,Phase.PAUSING,Phase.PAUSED,Phase.RETRY):
            self.stop_dialog=self.controller.client
            if s.phase==Phase.RUNNING:
                self.send(Op.PAUSE,client=self.stop_dialog)

    def confirm_end(self,s):
        client=self.stop_dialog
        if not client:
            return
        if not s or client is not self.controller.client or s.phase not in (1,2,3,4):
            self.stop_dialog=None
        elif s.phase in (Phase.PAUSED,Phase.RETRY) and s.belt==0 and not self.controller.action_pending:
            self.stop_dialog=None
            prompt=("Are you sure you want to stop the program?\n\nAny objects held by the gripper will be dropped and the robot will return home.\n\nConfirm that the drop zone and return path are clear. A held camera will be returned to its dock.")
            if messagebox.askokcancel("Full cycle stop",prompt,default="cancel"):
                self.send(Op.END,1,client)

    def retry(self):
        s=self.current()
        if s and s.phase==Phase.RETRY:
            client=self.controller.client
            if messagebox.askokcancel("Retry inspection","Confirm the object is repositioned, everyone is clear, and cell safeguards are restored. A successful capture resumes sorting.",default="cancel"):
                self.send(Op.RETRY,1,client)

    def visit(self,offset):
        s=self.current()
        if not s or s.phase not in IDLE or s.load:
            return
        selection=self.tree.selection()
        target=s.cursor+offset if offset else int(selection[0]) if selection else 0
        if not 1<=target<=len(self.poses):
            return
        client=self.controller.client
        p=self.poses[target-1]
        if self.confirmed_session is not client or p.low:
            start = self.poses[s.cursor-1].name
            route = f"Move from {start} to {p.name}." if offset else f"Visit {p.name} through Home."
            prompt=route+" Confirm the gripper is empty, the camera is docked and the route is clear."
            if p.low:
                prompt+=" Confirm the selected slot or station is empty."
            if not messagebox.askokcancel("Visit taught pose",prompt,default="cancel"):
                return
            self.confirmed_session=client
        command = {-1:Op.PREVIOUS, 0:Op.VISIT, 1:Op.NEXT}[offset]
        self.send(command,target+1000*p.low,client)

    def tick(self):
        if self.closing:
            return
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=="frame":
                    self._render_frame(value)
                elif kind=="calibrated":
                    inspector,previous,updated=value
                    if self.can_edit() and self.inspector is inspector and self.classifier is previous:
                        self.classifier=updated
                        inspector.classifier=updated
                        self.notice.set("Classic calibration saved and active for the next capture.")
                    else:
                        self.notice.set("Calibration saved. Reload Classic vision while idle or paused to apply it.")
                elif kind=="error":
                    self.notice.set(value)
                    messagebox.showerror("Setup",value)
                elif kind=="status":
                    self.notice.set(value)
        except queue.Empty:
            pass
        ctrl=self.controller
        connected=bool(ctrl and ctrl.connected)
        s=self.current()
        self.snapshot=s
        self._update_listener_banner(connected)
        if ctrl and ctrl.events:
            self.notice.set(ctrl.events.popleft())
        if self.was_connected and not connected:
            self.notice.set("Pendant disconnected. Reconcile the cell, return to taught Home and press Play on the pendant. PC listeners are still ready.")
        self.was_connected=connected
        self.confirm_end(s)
        pending=bool(ctrl and ctrl.action_pending)
        ready=bool(s and not pending and not self.stop_dialog)
        phase=Phase(s.phase) if s else None
        if phase==Phase.RETRY and self.previous_phase!=Phase.RETRY:
            self.run_tabs.select(0)
        self.previous_phase=phase
        idle=ready and phase in IDLE
        def enable(widget,on):
            widget.configure(state="normal" if on else "disabled")
        enable(self.batch_button,idle)
        self.pause_button.configure(text="Continue" if phase==Phase.PAUSED else "Pause")
        enable(self.pause_button,ready and phase in (Phase.RUNNING,Phase.PAUSED))
        enable(self.end_button,ready and phase in (Phase.RUNNING,Phase.PAUSING,Phase.PAUSED,Phase.RETRY))
        if phase==Phase.RETRY:
            self.retry_note.set("Inspection needs attention. Follow the cell’s safeguarded access procedure to reposition the object. Clear the cell before retrying.")
            self.retry_button.pack(fill="x",pady=4)
        else:
            self.retry_note.set("")
            self.retry_button.pack_forget()
        enable(self.retry_button,ready and phase==Phase.RETRY)
        for b,ok in zip(self.nav,(s and s.cursor>1,s and s.cursor<len(self.poses),bool(self.tree.selection()))):
            enable(b,idle and ok)
        self.method_picker.configure(state="readonly" if not self.starting and not pending and not self.stop_dialog and (not s or phase in SWITCHABLE) else "disabled")
        enable(self.start_button,not self.starting and not ctrl)
        if self.live:
            enable(self.host_entry,not self.starting and not ctrl)
        if s:
            total=s.cylinder+s.cube
            self.completed.set(f"{total} of 12 sorted")
            self.progress.configure(value=total)
            self.counts.set(f"Cylinders   {s.cylinder} / 6      Cubes   {s.cube} / 6")
            label=("Unknown","Cylinder","Cube")[s.shape]
            self.last_result.set(f"{label} · request {s.request_id}" if s.request_id else "Awaiting first inspection")
            pose=self.poses[s.cursor-1].name
            if self.highlighted_step!=s.cursor:
                if self.highlighted_step:
                    self.tree.item(str(self.highlighted_step),tags=())
                self.tree.item(str(s.cursor),tags=("reached",))
                self.tree.see(str(s.cursor))
                self.highlighted_step=s.cursor
            self.pose_status.set(f"Reached: {pose}" if phase in IDLE else "Taught steps are available when the controller is idle.")
            load=("empty","object","camera")[s.load]
            reasons={3:"Command unavailable in this state",10:"Confirm a valid empty target",14:"Destination is full",
                     15:"Pallet count mismatch",16:"Unknown route or load",18:"Robot left its confirmed pose",
                     106:"Inspection timed out",120:"Request IDs exhausted",121:"Vision socket send failed",
                     122:"Stale inspection reply",123:"Invalid inspection reply",130:"Sensor timed out",
                     140:"Invalid control frame",141:"Partial control frame",142:"PC heartbeat lost",143:"Control disconnected"}
            if 101<=s.reason<=110:
                detail=Status(s.reason-100).name.replace("_"," ").lower()
            else:
                detail=reasons.get(s.reason,f"Controller reason {s.reason}")
            issue=f" · {detail}" if s.reason else ""
            if s.retry:
                issue=f" · {Status(s.retry).name.replace('_',' ').lower()}"
            self.status.set(f"{phase.name.title()}  |  Step {s.step:02}  |  Gripper {load}  |  Fed {s.fed}/12  |  Belt {'on' if s.belt else 'off'}{issue}")
        else:
            self.status.set("Waiting for the pendant" if self.live else "Connecting simulator")
        if self.source and not self.viewer_busy:
            self._preview()
        self.window.after(120,self.tick)
