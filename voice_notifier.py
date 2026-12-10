import queue
import subprocess
import threading

_speech_queue = queue.Queue(maxsize=10)

def _audio_worker():
    while True:
        text = _speech_queue.get()
        if text is None:
            break
        try:
            p1 = subprocess.Popen(
                ["espeak-ng", "-v", "vi", "-s", "145", "--stdout", text],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["aplay", "-q", "-D", "plughw:0,0"],
                stdin=p1.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            if p1.stdout:
                p1.stdout.close()
            p1.wait(timeout=2)
        except Exception as e:
            print(f"[VOICE] Lỗi phát loa AUX: {e}")
        finally:
            _speech_queue.task_done()

threading.Thread(target=_audio_worker, daemon=True).start()

def speak(text: str):
    if text:
        try:
            _speech_queue.put_nowait(text)
        except queue.Full:
            pass
