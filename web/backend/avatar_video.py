"""Wav2Lip renderer. The gateway runs this module in a separate process."""
import math
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
from scipy import signal
from scipy.io import wavfile

from . import config
from .avatar_face import face_box

def mel_features(wav):
    rate, pcm = wavfile.read(wav)
    pcm = pcm[:round(rate * config.AVATAR_MAX_SECONDS)]
    samples = pcm.astype(np.float32) / 32768
    gcd = math.gcd(rate, 16000)
    samples = signal.resample_poly(samples, 16000//gcd, rate//gcd)
    emphasized = signal.lfilter([1, -.97], [1], samples)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(emphasized, 400), 800)[::200]
    amplitude = np.abs(np.fft.rfft(frames * signal.windows.hann(800, sym=False))).T
    # Slaney mel scale and area normalization used by the Wav2Lip checkpoint.
    logstep = np.log(6.4)/27
    mel_points = np.linspace(55/(200/3), 15+np.log(7600/1000)/logstep, 82)
    hz = np.where(mel_points < 15, mel_points*(200/3), 1000*np.exp((mel_points-15)*logstep))
    bins = np.fft.rfftfreq(800, 1/16000)
    left = (bins-hz[:-2,None]) / np.diff(hz)[:-1,None]
    right = (hz[2:,None]-bins) / np.diff(hz)[1:,None]
    bank = np.maximum(0, np.minimum(left, right)) * (2/(hz[2:]-hz[:-2]))[:,None]
    db = 20*np.log10(np.maximum(1e-5, bank @ amplitude))-20
    return np.clip(8*(db+100)/100-4, -4, 4).astype("float32"), len(samples)/16000


@contextmanager
def frames(source):
    if source.suffix.lower() != ".mp4":
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError("Не удалось открыть фото аватара.")
        yield image, None
        return
    capture = cv2.VideoCapture(str(source))
    try:
        def next_frame():
            ok, frame = capture.read()
            if not ok:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = capture.read()
            if not ok:
                raise ValueError("Не удалось прочитать видеозаготовку аватара.")
            return frame
        yield next_frame(), next_frame
    finally:
        capture.release()


def face_input(frame, box):
    x, y, right, bottom = box
    crop = cv2.resize(frame[y:bottom, x:right], (96, 96))
    masked = crop.copy()
    masked[48:] = 0
    return np.concatenate((masked, crop), axis=2).transpose(2, 0, 1)[None].astype("float32") / 255


def render(source, wav, output, progress):
    with frames(source) as (first, next_frame):
        render_frames(first, next_frame, wav, output, progress)


def render_frames(first, next_frame, wav, output, progress):
    box = face_box(first)
    x, y, r, b = box
    visual = face_input(first, box)
    mel, seconds = mel_features(wav)
    mel = np.pad(mel, ((0,0),(0,16)), mode="edge")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = config.WAV2LIP_THREADS
    model = ort.InferenceSession(str(config.WAV2LIP_MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    visual_name = next(i.name for i in model.get_inputs() if i.shape[1] == 6)
    sound_name = next(i.name for i in model.get_inputs() if i.name != visual_name)
    feeds = {visual_name: visual}
    height,width = first.shape[:2]
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
               "-s",f"{width}x{height}","-r","25","-i","pipe:0","-i",str(wav),"-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v","libx264","-preset","veryfast","-pix_fmt","yuv420p","-c:a","aac","-shortest","-movflags","+faststart",str(output)]
    total = math.ceil(seconds*25)
    progress(0, total)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for n in range(total):
                if n and next_frame:
                    frame = next_frame()
                    feeds[visual_name] = face_input(frame, box)
                else:
                    frame = first.copy()
                start = int(n*80/25)
                feeds[sound_name] = mel[None,None,:,start:start+16]
                prediction = model.run(None, feeds)[0][0].transpose(1,2,0)
                patch = cv2.resize(np.clip(prediction*255,0,255).astype("uint8"), (r-x,b-y))
                # Preserve the eyes and forehead of the original photograph.
                half = (b-y)//2
                frame[y+half:b,x:r] = patch[half:]
                encoder.stdin.write(frame.tobytes())
                if (n + 1) % 10 == 0:
                    progress(n + 1, total)
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Не удалось собрать видео.")
    progress(total, total)


if __name__ == "__main__":
    source, wav, output = map(Path, sys.argv[1:])
    render(source, wav, output, lambda done, total: print(done, total, flush=True))
