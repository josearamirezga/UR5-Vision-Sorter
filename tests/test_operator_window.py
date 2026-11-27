"""Exercise real Tk button callbacks, both classifiers and the two loopback listeners."""
import time
import tkinter as tk
import unittest
from unittest.mock import patch
from vision_sorter.operator_gui import OperatorApplication
from vision_sorter.operator_flow import Phase


class WindowTest(unittest.TestCase):
    def test_pose_batch_pause_switch_retry_and_end(self):
        window=tk.Tk()
        window.withdraw()
        failures=[]
        window.report_callback_exception=lambda typ,value,tb:failures.append(str(value))
        def wait(condition,timeout=15):
            end=time.monotonic()+timeout
            while time.monotonic()<end:
                window.update()
                self.assertFalse(failures,failures)
                if condition():
                    return
                time.sleep(.01)
            self.fail("Timed out: "+app.status.get()+" / "+app.notice.get())
        def active(widget):
            return str(widget.cget("state"))=="normal"
        with patch("cv2.VideoCapture",side_effect=AssertionError("Hardware access in simulation")), \
                patch("tkinter.messagebox.askokcancel",return_value=True) as confirm, \
                patch("tkinter.messagebox.showerror",side_effect=lambda *a,**k:failures.append(str(a))):
            app=OperatorApplication(window,live=False)
            try:
                wait(lambda:active(app.batch_button))
                app.simulator.delay=.015
                endpoints=(app.controller,app.controller.client,app.inspector,app.source,app.server)
                app.run_tabs.select(1)
                app.tree.selection_set("4")
                app.nav[2].invoke()
                wait(lambda:app.snapshot.cursor==4 and active(app.nav[0]))
                engine=app.simulator.engine
                with patch.object(engine,"launch",wraps=engine.launch) as moves:
                    app.nav[1].invoke()
                    wait(lambda:app.snapshot.cursor==5 and active(app.nav[0]))
                    self.assertEqual([call.args[0] for call in moves.call_args_list],
                                     [app.poses[4].enter[-1]])
                with patch.object(engine,"launch",wraps=engine.launch) as moves:
                    confirm.return_value=False
                    app.nav[0].invoke()
                    self.assertIn("empty",confirm.call_args.args[1])
                    moves.assert_not_called()
                    self.assertEqual(app.snapshot.cursor,5)
                    confirm.return_value=True
                    app.nav[0].invoke()
                    wait(lambda:app.snapshot.cursor==4 and active(app.nav[0]))
                    self.assertEqual([call.args[0] for call in moves.call_args_list],
                                     [app.poses[3].enter[-1]])
                app.run_tabs.select(0)
                app.shape.set("empty")
                app.change_shape()
                app.batch_button.invoke()
                wait(lambda:app.snapshot.phase==Phase.RUNNING and active(app.pause_button))
                app.pause_button.invoke()
                wait(lambda:app.snapshot.phase==Phase.PAUSED and active(app.pause_button))
                self.assertEqual(str(app.pause_button.cget("text")),"Continue")
                self.assertFalse(any(active(b) for b in app.nav))
                old=app.inspector.classifier
                app.method.set("Neural network")
                with patch("vision_sorter.operator_gui.NeuralClassifier",side_effect=ValueError("unavailable")):
                    app.change_method()
                self.assertIs(app.inspector.classifier,old)
                self.assertEqual(app.method.get(),"Classic vision")
                app.method.set("Neural network")
                app.change_method()
                self.assertEqual(app.inspector.classifier.method,"neural")
                app.pause_button.invoke()
                wait(lambda:app.snapshot.phase==Phase.RETRY and active(app.retry_button))
                rid=app.snapshot.request_id
                self.assertEqual((app.snapshot.load,app.snapshot.belt),(2,0))
                app.shape.set("batch (6+6)")
                app.change_shape()
                app.retry_button.invoke()
                wait(lambda:app.snapshot.request_id>rid and app.snapshot.cylinder==1)
                confirm.return_value=False
                app.end_button.invoke()
                wait(lambda:app.snapshot.phase==Phase.PAUSED and app.stop_dialog is None)
                self.assertEqual(app.snapshot.belt,0)
                confirm.return_value=True
                app.end_button.invoke()
                wait(lambda:app.snapshot.phase==Phase.COMPLETE and active(app.batch_button))
                self.assertEqual((app.snapshot.load,app.snapshot.cursor),(0,1))
                app.method.set("Classic vision")
                app.change_method()
                self.assertEqual(app.inspector.classifier.method,"classic")
                self.assertEqual(endpoints,(app.controller,app.controller.client,app.inspector,app.source,app.server))
                self.assertTrue(active(app.nav[1]))
            finally:
                app.close()
