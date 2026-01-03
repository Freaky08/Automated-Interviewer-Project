import sounddevice as sd
import numpy as np
import queue
import librosa
from scipy.io.wavfile import write
from transformers import WhisperProcessor, WhisperForConditionalGeneration

class STTAgent:
    def __init__(self):
        self.sampling_rate = 16000
        self.q = queue.Queue()
        self.stream = None

        self.processor = WhisperProcessor.from_pretrained("openai/whisper-small")
        self.model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

    def _callback(self, indata, frames, time, status):
        self.q.put(indata.copy())

    def start_recording(self):
        self.q.queue.clear()
        self.stream = sd.InputStream(
            samplerate=self.sampling_rate,
            channels=1,
            callback=self._callback
        )
        self.stream.start()

    def stop_and_transcribe(self, max_duration=300):
        self.stream.stop()
        self.stream.close()

        audio_data = []
        while not self.q.empty():
            audio_data.append(self.q.get())

        audio = np.concatenate(audio_data, axis=0)

        # Save audio
        write("temp.wav", self.sampling_rate, audio)

        # Load & transcribe
        speech, _ = librosa.load("temp.wav", sr=self.sampling_rate)
        inputs = self.processor(
            speech,
            sampling_rate=self.sampling_rate,
            return_tensors="pt"
        )

        predicted_ids = self.model.generate(
            inputs.input_features,
            language="en"
        )

        transcription = self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        return transcription.strip()
