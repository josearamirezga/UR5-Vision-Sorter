"""Scalar supervisor shared by the simulator and CB3 code generator."""
from enum import IntEnum


class Phase(IntEnum):
    IDLE = 0
    RUNNING = 1
    PAUSING = 2
    PAUSED = 3
    RETRY = 4
    VISITING = 5
    RETURNING = 6
    COMPLETE = 7
    STOPPED = 8
    FAULT = 9
    STARTING = 10
    FINISHING = 11


class Op(IntEnum):
    PING = 0
    START = 1
    PAUSE = 2
    CONTINUE = 3
    END = 4
    RETRY = 5
    VISIT = 6
    STOP = 7
    NEXT = 8
    PREVIOUS = 9


HOME = 100
DROP = 101
FIELDS = dict(phase=0, step=0, last=0, load=0, fed=0, cyl=0, cube=0,
              shape=0, request=0, reason=0, cursor=1, target=1, leg=0,
              path=0, pending_retry=0, active=0, busy=False, belt=0,
              sensor=0, sensor_time=0.0, clock=0.0, sensor_since=0.0,
              commissioned=True, automatic=True, conveyor_armed=False)


class Flow:
    """Network commands only set intent. Dispatch selects one worker leg at a time."""
    def new_batch(self):
        self.fed = 0
        self.cyl = 0
        self.cube = 0
        self.last = 0
        self.step = 1
        self.shape = 0
        self.pending_retry = 0
        self.sensor_time = 0.0
        self.sensor_since = self.clock
        self.phase = 1

    def command(self, op, arg):
        if op == 0:
            return
        if op == 7:
            self.abort(0)
            return
        if self.phase == 8 or self.phase == 9:
            return
        self.reason = 0
        if op == 1 and (self.phase == 0 or self.phase == 7) and arg == 1 and self.commissioned and self.automatic and self.load == 0:
            self.path = 200 + self.cursor
            self.leg = 0
            self.phase = 10
        elif op == 2 and self.phase == 1:
            if self.step == 13:
                self.sensor_time = self.sensor_time + self.clock - self.sensor_since
            self.phase = 2
        elif op == 3 and self.phase == 3 and self.pending_retry == 0:
            self.sensor_since = self.clock
            self.phase = 1
        elif op == 4 and (self.phase == 3 or self.phase == 4) and self.belt == 0 and not self.busy and arg == 1:
            self.path = 400 + self.last
            self.leg = 0
            self.phase = 6
            self.conveyor_armed = False
        elif op == 5 and self.phase == 4 and self.load == 2 and self.step == 28 and arg == 1:
            self.pending_retry = 0
            self.phase = 1
        elif (op == 6 or op == 8 or op == 9) and (self.phase == 0 or self.phase == 7) and self.commissioned and self.load == 0:
            row = arg % 1000
            if self.valid_target(arg) and (op == 6 or (op == 8 and row == self.cursor + 1) or (op == 9 and row == self.cursor - 1)):
                self.target = row
                if op == 8:
                    self.path = 700 + self.target
                elif op == 9:
                    self.path = 800 + self.target
                else:
                    self.path = 200 + self.cursor
                self.leg = 0
                self.phase = 5
            else:
                self.reason = 10
        else:
            self.reason = 3

    def finished_leg(self, action):
        if self.phase != 1 and self.phase != 2:
            self.leg = self.leg + 1
            return
        if action == 28 and self.pending_retry != 0:
            self.step = 28
            self.phase = 2
            return
        self.last = action
        self.step = action + 1
        if action == 12:
            self.fed = self.fed + 1
            self.sensor_time = 0.0
            self.sensor_since = self.clock
        elif action == 28:
            if (self.shape == 1 and self.cyl >= 6) or (self.shape == 2 and self.cube >= 6):
                self.abort(14)
        elif action == 36:
            if self.shape == 1:
                self.step = 37
            elif self.shape == 2:
                self.step = 43
            else:
                self.abort(16)
        elif action == 39:
            self.cyl = self.cyl + 1
        elif action == 45:
            self.cube = self.cube + 1
        elif action == 42 or action == 48:
            self.step = 55
        elif action == 55:
            if self.load != 0 or self.cyl + self.cube != self.fed:
                self.abort(15)
            elif self.fed == 12:
                self.step = 0
                self.conveyor_armed = False
                if self.phase != 2:
                    self.phase = 11
                self.path = 600
                self.leg = 0
            else:
                self.step = 1

    def dispatch(self):
        if self.busy:
            return
        if self.phase == 2:
            if self.belt == 0:
                if self.pending_retry != 0:
                    self.phase = 4
                else:
                    self.phase = 3
            return
        if self.phase == 1:
            if self.step == 0:
                self.phase = 11
                return
            if self.step == 13:
                if self.sensor == 1 and self.belt == 0 and self.sensor_ready():
                    self.finished_leg(13)
                elif self.sensor_time + self.clock - self.sensor_since >= 30.0:
                    self.abort(130)
                return
            self.launch(self.step)
        elif self.phase == 5 or self.phase == 6 or self.phase == 10 or self.phase == 11:
            action = self.route_leg(self.path, self.leg)
            if action < 0:
                self.abort(16)
            elif action != 0:
                self.launch(action)
            elif self.phase == 5 and self.path == 200 + self.cursor:
                self.cursor = 1
                self.path = self.target
                self.leg = 0
            elif self.phase == 10:
                self.cursor = 1
                self.new_batch()
            elif self.phase == 5:
                self.cursor = self.target
                self.phase = 0
            else:
                self.cursor = 1
                self.step = 0
                self.last = 0
                self.pending_retry = 0
                self.phase = 7
