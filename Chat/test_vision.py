import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parent))
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication
from app import ChatWindow
from storage import ChatStore
from training import TrainingManager, TrainingDialog

APP=QApplication.instance() or QApplication([])

class Fake(QObject):
    ready=Signal(dict)
    token=Signal(str,str)
    done=Signal(str,dict)
    failed=Signal(str,str,bool)
    def __init__(self):super().__init__();self.requests=[];self.cancelled=[];self.closed=False
    def generate(self,*args):self.requests.append(args)
    def generate_image(self,*args):self.requests.append(args)
    def cancel(self,r):self.cancelled.append(r)
    def close(self):self.closed=True
    def start(self):pass

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name).resolve()
        self.store=ChatStore(self.root/'state')
        self.text=Fake();self.image=Fake()
        self.window=ChatWindow(self.store,self.text,'light')
        self.window.ensure_image_backend=lambda:True
        self.window.image_backend=self.image;self.window.image_ready=True
        self.image.token.connect(self.window.on_token)
        self.image.done.connect(self.window.on_done)
        self.image.failed.connect(self.window.on_image_error)
        self.window.show();self.text.ready.emit({})
        self.picture=self.root/'Bild ä.png';self.picture.write_bytes(b'fixture')
    def tearDown(self):
        self.window.close();APP.processEvents();self.temp.cleanup()
    def attach(self):
        with patch('app.QFileDialog.getOpenFileName',return_value=(str(self.picture),'')):
            self.window.attach_image()
    def test_attachment_route_persist_and_remove(self):
        self.attach()
        self.assertEqual(self.window.selected_image,self.picture)
        self.window.input.setPlainText('Welche Farbe?');self.window.send()
        request,image,question=self.image.requests[0]
        self.assertEqual(question,'Welche Farbe?');self.assertEqual(image,self.picture)
        self.assertEqual(self.text.requests,[])
        self.image.token.emit(request,'Ein rotes Bild.')
        self.image.done.emit(request,{'cancelled':False})
        saved=ChatStore(self.root/'state')
        self.assertEqual(saved.chats[0]['messages'][0]['image'],str(self.picture))
        self.assertEqual(saved.chats[0]['messages'][1]['content'],'Ein rotes Bild.')
        self.window.clear_image()
        self.assertIsNone(self.window.selected_image)
        self.assertNotIn('image',self.store.chats[0])
    def test_image_cancel_keeps_original_chat(self):
        self.attach();old=self.window.active_chat
        self.window.input.setPlainText('Bild beschreiben');self.window.send()
        request=self.image.requests[0][0]
        self.window.new_chat()
        self.assertEqual(self.image.cancelled,[request])
        self.image.token.emit(request,'Teilantwort')
        self.image.done.emit(request,{'cancelled':True})
        self.assertEqual(self.store.get(old)['messages'][-1]['content'],'Teilantwort')
        self.assertEqual(self.store.get(self.window.active_chat)['messages'],[])
    def test_image_error_does_not_break_text_chat(self):
        self.attach();self.image.failed.emit('','Bildfehler',True)
        self.assertTrue(self.window.ready)
        self.assertFalse(self.window.image_ready)
        self.window.clear_image()
        self.window.input.setPlainText('Eine Textfrage');self.window.send()
        self.assertEqual(len(self.text.requests),1)
        self.image.failed.emit('','Spaeter Bildfehler',True)
        self.assertIsNotNone(self.window.pending)
    def test_recoverable_image_error_keeps_model_ready(self):
        self.attach()
        self.image.failed.emit('bad','Bitte eine kürzere Frage stellen.',False)
        self.assertTrue(self.window.image_ready)
        self.assertTrue(self.window.retry_button.isHidden())
    def test_training_type_and_command(self):
        manager=TrainingManager(self.root,self.root/'other')
        dialog=TrainingDialog(manager,self.root/'model',self.root/'tokenizer')
        dialog.kind.setCurrentIndex(dialog.kind.findData('images'))
        self.assertFalse(dialog.train_language.isHidden())
        self.assertTrue(dialog.fields['training'].text().endswith('training.jsonl'))
        executable=self.root/'build-main-gpu/Release/PhenexVision';executable.parent.mkdir(parents=True);executable.touch()
        fields=dict(kind='images',train_language=1,image_batch=2,epochs=1,output=str(self.root/'weights'))
        for name in ('model','tokenizer','training','validation','encoder'):
            file=self.root/name;file.write_text('fixture');fields[name]=str(file)
        with patch('training.subprocess.Popen') as spawn:
            spawn.return_value.poll.return_value=0
            manager.start(fields)
            args=spawn.call_args.args[0]
            self.assertEqual(args[0],str(executable))
            self.assertEqual(args[args.index('--train-language')+1],'1')
            self.assertEqual(args[args.index('--batch-size')+1],'2')
        manager.process=None;manager.timer.stop();dialog.close();dialog.deleteLater()

if __name__=='__main__':unittest.main(verbosity=2)
