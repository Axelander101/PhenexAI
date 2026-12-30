import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import codecs
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PySide6.QtCore import QObject, Signal, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from app import ChatWindow
from backend import BackendClient
from storage import ChatStore, make_prompt

APP = QApplication.instance() or QApplication([])
APP.setStyle('Fusion')


class FakeBackend(QObject):
    ready = Signal(dict)
    token = Signal(str, str)
    done = Signal(str, dict)
    failed = Signal(str, str, bool)
    def __init__(self):
        super().__init__();self.requests=[];self.cancellations=[];self.closed=False
    def generate(self, *args):self.requests.append(args)
    def cancel(self, request):self.cancellations.append(request)
    def close(self):self.closed=True
    def start(self):pass


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='phenex-ui-tests-')
        self.store = ChatStore(Path(self.tmp.name))
        self.backend = FakeBackend()
        self.window = ChatWindow(self.store, self.backend, 'light')
        self.window.show();QTest.qWait(20)
    def tearDown(self):
        self.window.close();QTest.qWait(5);self.tmp.cleanup()
    def test_persistence_unicode_and_interruption(self):
        chat=self.store.chats[0];self.store.add(chat['id'],'user','Grüße 👋')
        self.store.add(chat['id'],'assistant','Eine Antwort','generating');self.store.save()
        loaded=ChatStore(Path(self.tmp.name))
        self.assertEqual(loaded.chats[0]['messages'][0]['content'],'Grüße 👋')
        self.assertEqual(loaded.chats[0]['messages'][1]['status'],'interrupted')
        self.assertEqual(list(Path(self.tmp.name).glob('.chats-*')),[])
    def test_corrupt_history_is_not_overwritten(self):
        self.store.path.write_text('{broken')
        with self.assertRaises(ValueError):ChatStore(Path(self.tmp.name))
        self.assertEqual(self.store.path.read_text(),'{broken')
    def test_send_stream_copy_and_controls(self):
        self.assertFalse(self.window.send_button.isEnabled())
        self.backend.ready.emit({})
        self.window.input.setPlainText('Was ist Wasser?')
        QTest.keyClick(self.window.input,Qt.Key.Key_Return)
        self.assertEqual(len(self.backend.requests),1)
        request,prompt=self.backend.requests[0]
        self.assertEqual(prompt,'Frage: Was ist Wasser?\nAntwort:')
        self.backend.token.emit(request,'Grüße <b>👋</b>')
        answer=self.window.pending_message()
        view=self.window.message_views[answer['id']]
        self.assertEqual(view.text.textFormat(),Qt.TextFormat.PlainText)
        self.backend.done.emit(request,{'cancelled':False})
        QTest.mouseClick(view.copy,Qt.MouseButton.LeftButton)
        self.assertEqual(APP.clipboard().text(),'Grüße <b>👋</b>')
        self.assertIsNone(self.window.pending)
        self.assertEqual(ChatStore(Path(self.tmp.name)).chats[0]['messages'][-1]['content'],'Grüße <b>👋</b>')
    def test_new_chat_during_generation_keeps_answers_separate(self):
        self.backend.ready.emit({});old=self.window.active_chat
        self.window.input.setPlainText('Erste Frage');self.window.send()
        request=self.backend.requests[0][0]
        self.window.new_chat();new=self.window.active_chat
        self.assertNotEqual(old,new);self.assertEqual(self.backend.cancellations,[request])
        self.backend.token.emit(request,'Teilantwort')
        self.backend.done.emit(request,{'cancelled':True})
        self.assertEqual(self.store.get(new)['messages'],[])
        self.assertEqual(self.store.get(old)['messages'][-1]['content'],'Teilantwort')
        self.assertEqual(self.store.get(old)['messages'][-1]['status'],'cancelled')
    def test_shift_enter_and_error_recovery(self):
        self.backend.ready.emit({});self.window.input.setPlainText('Zeile')
        QTest.keyClick(self.window.input,Qt.Key.Key_Return,Qt.KeyboardModifier.ShiftModifier)
        self.assertIn('\n',self.window.input.toPlainText());self.assertEqual(self.backend.requests,[])
        self.window.send();request=self.backend.requests[0][0]
        self.backend.failed.emit(request,'Testfehler',True)
        self.assertIsNone(self.window.pending);self.assertFalse(self.window.ready)
        self.assertTrue(self.window.error_banner.isVisible())
    def test_incremental_utf8(self):
        client=BackendClient(Path('unused'),Path('unused'),Path('unused'))
        client.decoders['a']=codecs.getincrementaldecoder('utf-8')('replace')
        got=[];client.token.connect(lambda request,text:got.append(text))
        raw='ü👋'.encode('utf-8')
        for byte in raw:client.handle({'type':'token','id':'a','bytes_hex':bytes([byte]).hex()})
        client.handle({'type':'done','id':'a','cancelled':False})
        self.assertEqual(''.join(got),'ü👋')
    def test_prompt_limit(self):
        p=make_prompt([{'role':'user','content':'ä'*40000}])
        self.assertLessEqual(len(p.encode('utf-8')),60000);self.assertTrue(p.endswith('Antwort:'))


if __name__=='__main__':unittest.main(verbosity=2)
