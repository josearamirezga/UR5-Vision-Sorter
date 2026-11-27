"""Operator protocol v2 over the existing three-integer control socket."""
from dataclasses import dataclass, astuple
import json
import socket
import struct
import time
from .config import ROOT
from .control import ControlServer
from .operator_flow import Phase, Op
from .operator_routes import catalog
from .sequence import load_manifest


def operator_manifest():
    manifest=load_manifest()
    release=json.loads((ROOT/"robot/PalletSort_Operator/release.json").read_text())
    if manifest["build_id"] != release["base"] or len(catalog(manifest)) != release["poses"]:
        raise ValueError("Operator release and taught pose manifest do not match")
    manifest["build_id"]=release["build_id"]
    manifest.pop("legacy_build_id",None)
    return manifest


@dataclass(frozen=True)
class Report:
    sequence:int=0
    phase:int=0
    step:int=0
    last:int=0
    load:int=0
    fed:int=0
    cylinder:int=0
    cube:int=0
    shape:int=0
    request_id:int=0
    reason:int=0
    sensor:int=0
    belt:int=0
    cursor:int=1
    retry:int=0
    active:int=0

    def encode(self):
        return ("("+",".join(map(str,astuple(self)))+")\n").encode("ascii")

    @classmethod
    def parse(cls,line,pose_count):
        import re
        if len(line)>255 or not re.fullmatch(rb"\(\d+(?:\.0+)?(?:,\d+(?:\.0+)?){15}\)",line):
            raise ValueError("Malformed operator telemetry")
        s=cls(*(int(x.split(b".",1)[0]) for x in line[1:-1].split(b",")))
        Phase(s.phase)
        if (max(s.step,s.last)>55 or s.load>2 or s.shape>2 or s.fed>12
                or max(s.cylinder,s.cube)>6 or max(s.sensor,s.belt)>1
                or not 1<=s.cursor<=pose_count or s.retry not in (0,1,2,4,9,10)):
            raise ValueError("Invalid operator telemetry fields")
        return s


class OperatorServer(ControlServer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.latest=Report()
        self.pose_count=len(catalog(load_manifest()))

    def send(self,op,arg=0,*,client=None):
        op=Op(op)
        if type(arg) is not int or not 0<=arg<=2_000_000_000:
            raise ValueError("Control argument must be an unsigned application integer")
        with self.lock:
            if not self.connected or (client is not None and client is not self.client):
                raise ConnectionError("Control session changed. Check the pendant.")
            if op==Op.STOP:
                self.queue.clear()
            elif self.action_pending:
                raise RuntimeError("Waiting for robot acknowledgement")
            self.queue.append((op,arg))
            self.action_pending=True
            self.active_sequence=0

    def _connection(self,client):
        # Reader retains fragmented bytes between polls. A new HELLO always starts idle.
        client.settimeout(.04)
        pending=b""
        last_seen=time.monotonic()
        last_sent=0.
        handshaken=False
        while not self.stop_event.is_set():
            now=time.monotonic()
            if now-last_seen>2:
                raise ConnectionError("Robot heartbeat lost")
            if handshaken:
                with self.lock:
                    item=self.queue.popleft() if self.queue else None
                    if item or now-last_sent>=.25:
                        self.sequence+=1
                        op,arg=item or (Op.PING,0)
                        client.sendall(struct.pack("!iii",self.sequence,int(op),arg))
                        last_sent=now
                        if item:
                            self.active_sequence=self.sequence
                            self.audit("command",sequence=self.sequence,command=op.name,argument=arg)
            try:
                data=client.recv(2048)
            except socket.timeout:
                continue
            if not data:
                return
            pending+=data
            while b"\n" in pending:
                line,pending=pending.split(b"\n",1)
                if not handshaken:
                    if line!=f"HELLO 2 {self.build_id}".encode():
                        raise ValueError(f"Pendant release mismatch. Load PalletNav_{self.build_id[:8]}.urp and its matching script.")
                    with self.lock:
                        self.latest=Report()
                        self.queue.clear()
                        self.sequence=0
                        self.active_sequence=0
                        self.action_pending=False
                        self.last_audited=None
                        self.peer_build=self.build_id
                        self.connected=True
                    handshaken=True
                    self.audit("connected")
                else:
                    report=Report.parse(line,self.pose_count)
                    if not self.latest.sequence<=report.sequence<=self.sequence:
                        raise ValueError("Stale or future robot acknowledgement")
                    with self.lock:
                        self.latest=report
                        if self.active_sequence and report.sequence>=self.active_sequence:
                            self.action_pending=False
                    values=astuple(report)[1:]
                    if values!=self.last_audited:
                        self.audit("state",**report.__dict__)
                        self.last_audited=values
                    self.callback(report)
                last_seen=time.monotonic()
            if len(pending)>512:
                raise ValueError("Overlong control message")
