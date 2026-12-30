import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
import fcntl
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PySide6.QtWidgets import QApplication
from training import TrainingManager, TrainingDialog
from theme import apply_theme

app = QApplication.instance() or QApplication([])

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manager = TrainingManager(self.root, self.root/'state')
        self.dialog = TrainingDialog(self.manager, self.root/'model', self.root/'tokenizer')
    def tearDown(self):
        self.dialog.close()
        self.manager.timer.stop()
        if self.manager.process is not None and self.manager.process.poll() is None:
            self.manager.write(stop=1)
            self.manager.process.wait(timeout=5)
        self.dialog.deleteLater()
        app.processEvents()
        self.temp.cleanup()
    def test_live_modes_pause_stop_persistence(self):
        self.dialog.mode.setCurrentIndex(self.dialog.mode.findData('background'))
        self.assertEqual(self.manager.settings['activity'],10)
        self.dialog.activity.setValue(35)
        self.assertIn('activity=35', self.manager.control.read_text())
        self.dialog.mode.setCurrentIndex(self.dialog.mode.findData('full'))
        self.assertFalse(self.dialog.activity.isEnabled())
        self.dialog.mode.setCurrentIndex(self.dialog.mode.findData('auto'))
        self.assertTrue(self.dialog.activity.isEnabled())
        self.dialog.pause()
        self.assertEqual(self.manager.settings['paused'],1)
        self.dialog.pause()
        self.manager.write(stop=1)
        attached = TrainingManager(self.root,self.root/'state')
        self.assertEqual(attached.settings['mode'],'auto')
        self.assertEqual(attached.settings['stop'],1)
        attached.timer.stop()
    def test_attach_lock_and_enabled_live_controls(self):
        self.manager.write()
        lock=Path(str(self.manager.control)+'.lock')
        with lock.open('w') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.manager.refresh()
            self.assertTrue(self.manager.running())
            self.assertFalse(self.dialog.start_button.isEnabled())
            self.assertTrue(self.dialog.mode.isEnabled())
            self.assertTrue(self.dialog.pause_button.isEnabled())
        self.assertFalse(self.manager.running())
    def test_programming_mix_controls(self):
        self.dialog.mix_programming.setChecked(True)
        self.assertIn('Weights/Programming', self.dialog.fields['output'].text())
        self.assertFalse(self.dialog.fields['extra_training'].isHidden())
        self.assertEqual(self.dialog.extra_percent.value(), 30)
        self.dialog.kind.setCurrentIndex(self.dialog.kind.findData('images'))
        self.assertTrue(self.dialog.mix_programming.isHidden())
        self.assertTrue(self.dialog.path_rows['extra_training'][1].isHidden())

    def test_missing_files_does_not_launch(self):
        with self.assertRaises(RuntimeError): self.manager.start(dict(model='missing'))
        self.assertIsNone(self.manager.process)
    def test_detached_worker_stops_with_control_and_survives_dialog_close(self):
        executable=self.root/'build-main-gpu/Release/phenex_background_train'
        executable.parent.mkdir(parents=True)
        executable.write_text('''#!/usr/bin/env python3
import sys,time,fcntl
from pathlib import Path
args=dict(zip(sys.argv[1::2],sys.argv[2::2]))
import json
Path(args['--output']).mkdir(parents=True,exist_ok=True)
(Path(args['--output'])/'args.json').write_text(json.dumps(args))
control=Path(args['--control'])
with Path(str(control)+'.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for i in range(500):
  if 'stop=1' in control.read_text(): break
  time.sleep(.01)
''')
        executable.chmod(0o755)
        fields={}
        for key in ('model','tokenizer','training','validation'):
            file=self.root/key; file.write_text('fixture'); fields[key]=str(file)
        fields.update(output=str(self.root/'weights'),epochs=0,mix_programming=1,extra_percent=35)
        for key in ('extra_training','extra_validation'):
            path=self.root/key;path.write_text('fixture');fields[key]=str(path)
        self.manager.start(fields)
        self.dialog.close()
        self.assertTrue(self.manager.running())
        deadline=time.monotonic()+3
        arguments=self.root/'weights/args.json'
        while not arguments.exists() and time.monotonic()<deadline: time.sleep(.01)
        passed=json.loads(arguments.read_text())
        self.assertEqual(passed['--extra-percent'],'35')
        self.assertEqual(passed['--extra-training'],fields['extra_training'])
        self.manager.write(mode='background',activity=10)
        self.manager.write(stop=1)
        self.assertEqual(self.manager.process.wait(timeout=5),0)
        self.assertFalse(self.manager.running())

if __name__=='__main__': unittest.main(verbosity=2)
