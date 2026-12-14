
import pyttsx3
import threading
import queue


class RobotVoice:
    def __init__(self):
        self.messages = queue.Queue(maxsize=2)
        self.running = True

        # Jalankan mesin suara di thread terpisah
        self.worker = threading.Thread(
            target=self._voice_worker,
            daemon=True
        )
        self.worker.start()

    def _voice_worker(self):
        try:
            engine = pyttsx3.init()

            # Pengaturan suara robot
            engine.setProperty("rate", 165)
            engine.setProperty("volume", 0.9)

            # Pilih suara bahasa Inggris jika tersedia
            voices = engine.getProperty("voices")
            for voice in voices:
                name = voice.name.lower()
                if "english" in name or "david" in name or "zira" in name:
                    engine.setProperty("voice", voice.id)
                    break

            while self.running:
                message = self.messages.get()

                if message is None:
                    break

                engine.say(message)
                engine.runAndWait()

            engine.stop()

        except Exception as error:
            print("Robot Voice Error:", error)

    def speak(self, message):
        # Tidak menumpuk terlalu banyak suara
        try:
            self.messages.put_nowait(message)
        except queue.Full:
            pass

    def close(self):
        self.running = False

        try:
            self.messages.put_nowait(None)
        except queue.Full:
            pass

        self.worker.join(timeout=2)
