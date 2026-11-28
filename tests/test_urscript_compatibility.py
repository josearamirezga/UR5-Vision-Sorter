"""CB3-specific regressions for generated script names and startup pose checks.

The supplied physical export supplies the baseline controller/URCap call inventory.
Additional names are documented in the official SW3.15 Script Manual.
These static checks do not replace compilation on PolyScope.
"""
import re
import unittest
from vision_sorter.config import ROOT
from vision_sorter.sequence import SOURCE

KEYWORDS={"if","elif","while","and","or","not"}
CB3_ADDITIONS={
    "floor","str_cat","socket_read_ascii_float","socket_read_binary_integer",
    "socket_send_string","socket_send_byte","socket_open","socket_close",
    "get_actual_joint_positions","get_actual_tcp_pose","get_standard_digital_in",
    "set_standard_digital_out","stopj","stopl","popup","sleep","sync",
}


def external_calls(text):
    text=re.sub(r'"(?:\\.|[^"\\])*"','""',text)
    text="\n".join(line.split("#",1)[0] for line in text.splitlines())
    defined=set(re.findall(r"^\s*(?:def|thread)\s+(\w+)\s*\(",text,re.M))
    called=set(re.findall(r"\b([A-Za-z_]\w*)\s*\(",text))
    return called-defined-KEYWORDS


class CB3ScriptCompatibilityTests(unittest.TestCase):
    def test_no_unresolved_calls_beyond_taught_export_and_documented_cb3_api(self):
        original=(SOURCE/"180963.script").read_text(encoding="utf-8-sig")
        original_definitions=set(re.findall(r"^\s*(?:def|thread)\s+(\w+)\s*\(",original,re.M))
        allowed=external_calls(original)|original_definitions|CB3_ADDITIONS
        for name in ("camera_sorter_controller.script","CameraInspectionSorter.script"):
            text=(ROOT/"robot/camera_inspection"/name).read_text(encoding="utf-8")
            with self.subTest(file=name):
                self.assertFalse(external_calls(text)-allowed,
                                 "Unexpected external function in generated CB3 script")
                self.assertNotRegex(text,r"\babs\s*\(")

    def test_start_pose_guard_rejects_both_signs_and_keeps_boundary(self):
        text=(ROOT/"robot/camera_inspection/camera_sorter_controller.script").read_text(encoding="utf-8")
        main=text.split("def vs_main():",1)[1]
        condition=next(line.strip()[3:-1] for line in main.splitlines()
                       if line.strip().startswith("if ") and "q[i]" in line)
        for i in range(6):
            for offset,rejected in ((-.031,True),(-.03,False),(-.029,False),
                                    (0.,False),(.029,False),(.03,False),(.031,True)):
                with self.subTest(joint=i,offset=offset):
                    q=[0.]*6
                    q[i]=offset
                    actual=eval(condition,{"__builtins__":{}},{"q":q,"home":[0.]*6,"i":i})
                    self.assertEqual(actual,rejected)


if __name__=="__main__":
    unittest.main()
