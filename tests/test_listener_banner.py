"""Exercise the live status banner through the normal Tk refresh, without hardware."""
import queue
import unittest
from unittest.mock import Mock

from vision_sorter.control import ControlServer
from vision_sorter.gui import Application
from vision_sorter.service import Server


class ListenerBannerTests(unittest.TestCase):
    def test_tick_tracks_listener_lifecycle_and_robot_handshake(self):
        app = Application.__new__(Application)
        app.live = True
        app.starting = app.closing = app.was_connected = False
        app.source = app.snapshot = app.controller = app.server = None
        app.events = queue.Queue()
        app.action_buttons = app.route_buttons = []
        app.tree, app.next_button, app.skip_button, app.visit_hint = (Mock() for _ in range(4))
        app.pending_start = None
        app.inspect_button, app.method_picker, app.start_button, app.host_entry = (Mock() for _ in range(4))
        app.window = Mock()
        app.status = Mock()
        app.mode_label = Mock()

        def check(expected):
            app.tick()
            self.assertEqual(app.mode_label.configure.call_args.kwargs["text"], expected)

        check("LIVE - LISTENERS OFF")
        app.starting = True
        app.server = Server({}, None)
        app.controller = ControlServer("127.0.0.1", 0, "test")
        check("LIVE - STARTING LISTENERS")
        for service in (app.server, app.controller):
            service.address = ("127.0.0.1", 1234)
            service.ready.set()
        app.starting = False
        check("LIVE - LISTENERS ON | WAITING FOR UR5")
        app.controller.connected = True
        check("LIVE - LISTENERS ON | ROBOT CONNECTED")
        app.controller.connected = False
        check("LIVE - LISTENERS ON | WAITING FOR UR5")
        app.controller.error = OSError("control listener closed")
        check("LIVE - CONTROL LISTENER OFF")
        app.controller.error = None
        app.server.stop_event.set()
        check("LIVE - VISION LISTENER OFF")
        app.controller.stop_event.set()
        check("LIVE - LISTENERS OFF")
        app.mode_label.reset_mock()
        app.live = False
        app.tick()
        app.mode_label.configure.assert_not_called()
