import re
import unittest

from kinect_vr.gui import KinectGui, _PAGE


class GuiPageTests(unittest.TestCase):
    def test_script_only_references_existing_element_ids(self):
        element_ids = set(re.findall(r'id="([^"]+)"', _PAGE))
        referenced = set(re.findall(r"\$\('([^']+)'\)", _PAGE))
        self.assertTrue(referenced)
        self.assertEqual(referenced - element_ids, set())

    def test_depth_canvas_exists_and_no_ir_canvas_is_referenced(self):
        self.assertIn('canvas id="depth"', _PAGE)
        self.assertNotIn('canvas id="ir"', _PAGE)
        self.assertNotIn("$('ir')", _PAGE)

    def test_initial_state_declares_capture_running(self):
        gui = KinectGui(backend="cpu")
        self.assertEqual(gui.backend, "cpu")
        self.assertTrue(gui._state["running"])


if __name__ == "__main__":
    unittest.main()
