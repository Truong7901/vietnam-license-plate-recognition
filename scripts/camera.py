"""Read webcam, video or RTSP locally and submit bounded frames to the API."""
import argparse
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path

import cv2
import httpx

cv2.setNumThreads(1)  # worker ops are small; leave cores for the decode thread and the API


def sharpness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] > 320:
        gray = cv2.resize(gray, (320, max(1, round(gray.shape[0] * 320 / gray.shape[1]))))
    # ponytail: whole-frame sharpness can favor background edges; use a gate ROI after camera calibration.
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_region(frame, roi):
    if roi is None:
        return frame
    height, width = frame.shape[:2]
    x,y,w,h = roi
    result = frame[round(y*height/100):round((y+h)*height/100), round(x*width/100):round((x+w)*width/100)]
    if min(result.shape[:2]) < 32:
        raise ValueError('ROI is smaller than 32 pixels; choose a larger region.')
    return result


def best_frame(capture, first, count, roi=None):
    best, score, sampled = first, sharpness(first), 1
    best_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    for _ in range(count - 1):
        valid, candidate = capture.read()
        if not valid:
            break
        candidate = crop_region(candidate, roi)
        sampled += 1
        candidate_score = sharpness(candidate)
        if candidate_score > score:
            best, score = candidate, candidate_score
            best_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    return best, score, sampled, best_time


def cap_frame(frame, roi):
    frame = crop_region(frame, roi)
    scale = min(1, 1280 / max(frame.shape[:2]))
    if scale < 1:
        frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
    return frame


def submit_frame(client, args, frame, score, sampled, started, sample_time, stream_id, label, video_time=None):
    frame = cap_frame(frame, None)
    success, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not success:
        return
    response = client.post(args.api.rstrip('/') + '/api/recognize',
                           files={'file': ('frame.jpg', data.tobytes(), 'image/jpeg')},
                           data={'source': label, 'save': str(args.save).lower(), 'confidence': args.confidence,
                                 'stream_id': stream_id, 'sample_time': sample_time})
    response.raise_for_status()
    result = response.json()
    print(json.dumps({'latency_ms': result['latency_ms'], 'detections': result['detections'],
                      'frames_compared': sampled, 'sharpness': round(score, 2),
                      'processing_ms': round((time.monotonic() - started) * 1000, 1),
                      'video_time': video_time}, ensure_ascii=False), flush=True)


class LatestFrameGrabber:
    """Decode thread for live sources (RTSP/webcam).

    Keeps only the freshest decoded frame (buffer=1 semantics) and reopens the
    source after a drop, so the sampling pace is set by --interval instead of
    decoder latency. File video stays on the serial path in main().
    """
    def __init__(self, source, roi=None, want_score=True):
        self.source = source
        self.roi = roi
        self.want_score = want_score
        self.stop_event = threading.Event()
        self.cond = threading.Condition()
        self.frame, self.score, self.at, self.seq, self.failed = None, 0., 0., -1, False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _open(self):
        # CAP_FFMPEG explicitly: the default Windows backend (MSMF) cannot open RTSP streams.
        capture = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG) if isinstance(self.source, str) else cv2.VideoCapture(self.source)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FPS, 30)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            capture.set(cv2.CAP_PROP_N_THREADS, 1)
        return capture

    def _run(self):
        while not self.stop_event.is_set():
            capture = self._open()
            if not capture.isOpened():
                if self.stop_event.wait(2):
                    break
                continue
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                # Crop+downscale+encode here, in the decode thread: a 2880p resize on the
                # sampling thread holds the GIL and delays frame completion/notify.
                frame = cap_frame(frame, self.roi)
                ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    continue
                with self.cond:
                    self.frame, self.score, self.at, self.seq = buf.tobytes(), (sharpness(frame) if self.want_score else 0.), time.monotonic(), self.seq + 1
                    self.cond.notify_all()
            capture.release()
            self.stop_event.wait(1)  # brief pause before reopening a dropped stream
        with self.cond:
            self.failed = True
            self.cond.notify_all()

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def wait_next(self, after_seq, timeout):
        with self.cond:
            if self.seq <= after_seq and not self.failed:
                self.cond.wait_for(lambda: self.seq > after_seq or self.failed or self.stop_event.is_set(), timeout)
            if self.seq > after_seq:
                return self.seq, self.frame, self.at, self.score
            return None


def submit_jpeg(client, args, jpeg, score, sampled, started, sample_time, stream_id, label):
    response = client.post(args.api.rstrip('/') + '/api/recognize',
                           files={'file': ('frame.jpg', jpeg, 'image/jpeg')},
                           data={'source': label, 'save': str(args.save).lower(), 'confidence': args.confidence,
                                 'stream_id': stream_id, 'sample_time': sample_time})
    response.raise_for_status()
    result = response.json()
    print(json.dumps({'latency_ms': result['latency_ms'], 'detections': result['detections'],
                      'frames_compared': sampled, 'sharpness': round(score, 2),
                      'processing_ms': round((time.monotonic() - started) * 1000, 1),
                      'video_time': None}, ensure_ascii=False), flush=True)


def _decode_producer(source, roi, queue, want_score):
    """Decode in a separate process: the sampling thread's cv2/NumPy work holds
    the GIL in bursts and clumps frame completion; a process cannot be starved that way.
    Sends ROI-cropped, <=1280px JPEG frames (seq, jpeg_bytes, monotonic_at, sharpness)
    so the sampling loop only has to POST."""
    import queue as queue_module
    cv2.setNumThreads(1)
    seq = -1
    while True:
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG) if isinstance(source, str) else cv2.VideoCapture(source)
        if not capture.isOpened():
            time.sleep(2)
            continue
        capture.set(cv2.CAP_PROP_FPS, 30)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        capture.set(cv2.CAP_PROP_N_THREADS, 1)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            seq += 1
            frame = cap_frame(frame, roi)
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                continue
            item = (seq, buf.tobytes(), time.monotonic(), sharpness(frame) if want_score else 0.)
            try:
                queue.put_nowait(item)
            except queue_module.Full:
                try:
                    queue.get_nowait()
                except Exception:
                    pass
                try:
                    queue.put_nowait(item)
                except Exception:
                    pass
        capture.release()
        time.sleep(1)  # brief pause before reopening a dropped stream


class ProcessGrabber:
    """Same wait_next/stop interface as LatestFrameGrabber, backed by _decode_producer."""
    def __init__(self, source, roi=None, want_score=True):
        import multiprocessing as mp
        self.ctx = mp.get_context('spawn')
        self.queue = self.ctx.Queue(maxsize=2)
        self.proc = self.ctx.Process(target=_decode_producer, args=(source, roi, self.queue, want_score), daemon=True)
        self.stop_event = threading.Event()
        self.latest_seq = -1

    @property
    def failed(self):
        return not self.proc.is_alive()

    def start(self):
        self.proc.start()

    def stop(self):
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=3)

    def wait_next(self, after_seq, timeout):
        import queue as queue_module
        deadline = time.monotonic() + max(0., timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                seq, jpeg, at, score = self.queue.get(timeout=remaining)
            except queue_module.Empty:
                return None
            self.latest_seq = max(self.latest_seq, seq)
            if seq > after_seq:
                return seq, jpeg, at, score


def run_live(args, source, roi, stream_id, stream_started):
    """Threaded-decode sampling loop for RTSP/webcam at the --fps pace."""
    import httpx
    want_score = args.burst > 1  # burst=1: sharpness is only log telemetry; skip its cost in the producer
    try:
        grabber = ProcessGrabber(source, roi, want_score)
    except Exception:
        grabber = LatestFrameGrabber(source, roi, want_score)  # fallback if spawning a process fails
    grabber.start()
    first = grabber.wait_next(-1, timeout=20)
    if first is None:
        grabber.stop()
        raise SystemExit('Cannot open the camera/video source.')
    seq, jpeg, at, score = first
    try:
        with httpx.Client(timeout=30, headers={'X-API-Key': os.getenv('PLATE_API_KEY', '')}) as client:
            # Anchored pacing grid: next_at advances by exactly one interval per submit, so
            # decode/processing jitter does not accumulate into the sampling period.
            next_at, last_submitted, last_sample_at = stream_started, -1, float('-inf')
            while not grabber.stop_event.is_set():
                item = grabber.wait_next(seq, timeout=max(.01, next_at - time.monotonic()))
                if item is not None:
                    seq, jpeg, at, score = item
                while time.monotonic() < next_at:
                    newer = grabber.wait_next(seq, timeout=next_at - time.monotonic())
                    if newer is None:
                        break
                    seq, jpeg, at, score = newer
                if seq <= last_submitted or at <= last_sample_at:
                    if grabber.failed:
                        break
                    continue
                started = time.monotonic()
                candidates = [(jpeg, at, score)]  # grabber already applied ROI crop + 1280px cap + JPEG
                if args.burst > 1:
                    deadline = at + args.interval * .75
                    while len(candidates) < args.burst and time.monotonic() < deadline:
                        newer = grabber.wait_next(seq, timeout=deadline - time.monotonic())
                        if newer is None:
                            break
                        seq, jpeg, at, score = newer
                        candidates.append((jpeg, at, score))
                best = max(range(len(candidates)), key=lambda i: candidates[i][2])
                jpeg, selected_at, score = candidates[best]
                try:
                    submit_jpeg(client, args, jpeg, score, len(candidates), started,
                                selected_at - stream_started, stream_id, 'camera-cli')
                except httpx.HTTPStatusError as error:
                    if error.response is None or error.response.status_code not in (409, 429):
                        raise
                    print(f'skipped frame ({error.response.status_code}): sample_time={selected_at - stream_started:.3f}',
                          file=sys.stderr, flush=True)
                last_submitted, last_sample_at = seq, selected_at
                next_at += args.interval
                if next_at < time.monotonic() - 5:
                    next_at = time.monotonic() + args.interval  # resync only after a multi-second stall; otherwise catch up
    except KeyboardInterrupt:
        pass
    finally:
        grabber.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='0', help='Webcam number, local video path or RTSP URL')
    parser.add_argument('--api', default='http://127.0.0.1:8000')
    parser.add_argument('--fps', type=float, default=5, help='Target recognition rate (1–15 frames/second); actual rate depends on API')
    parser.add_argument('--interval', type=float, help='Legacy sampling interval in seconds; overrides --fps')
    parser.add_argument('--burst', type=int, default=3, help='Pick the sharpest of 1–15 consecutive frames')
    parser.add_argument('--confidence', type=float, default=0.25, help='Detector threshold (0.1-0.95)')
    parser.add_argument('--save', action='store_true', help='Store frames with detections in history')
    parser.add_argument('--roi', help='Camera/video region in percent: x,y,width,height; saves the cropped region')
    args = parser.parse_args()
    if not math.isfinite(args.fps) or not 1 <= args.fps <= 15:
        parser.error('--fps must be between 1 and 15')
    if not math.isfinite(args.confidence) or not .1 <= args.confidence <= .95:
        parser.error('--confidence must be between 0.1 and 0.95')
    args.interval = args.interval if args.interval is not None else 1 / args.fps
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error('--interval must be positive')
    if not 1 <= args.burst <= 15:
        parser.error('--burst must be between 1 and 15')
    roi = None
    if args.roi:
        try:
            roi = [float(value) for value in args.roi.split(',')]
            x,y,w,h = roi
            if not all(math.isfinite(value) for value in roi) or min(x,y)<0 or min(w,h)<=0 or x+w>100 or y+h>100:
                raise ValueError()
        except ValueError:
            parser.error('--roi must be x,y,width,height inside 0–100 percent')
    source = int(args.source) if args.source.isdecimal() else args.source
    is_video = isinstance(source, str) and Path(source).is_file()
    if isinstance(source, str) and source.lower().startswith('rtsp://'):
        # Low-latency decode (H.264/H.265 via FFmpeg); long probes add seconds of startup lag.
        os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS',
                              'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|probesize;65536|analyzeduration;0')
    stream_id, stream_started = str(uuid.uuid4()), time.monotonic()
    if not is_video:
        # Live source: decode on its own thread so --fps pacing is not bound by decoder latency.
        run_live(args, source, roi, stream_id, stream_started)
        return
    # CAP_FFMPEG explicitly: the default Windows backend (MSMF) cannot open RTSP streams.
    capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG) if isinstance(source, str) else cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit('Cannot open the camera/video source.')
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    burst = min(args.burst, max(1, int(source_fps * args.interval))) if math.isfinite(source_fps) and source_fps > 0 else args.burst
    next_frame = 0
    try:
        with httpx.Client(timeout=30, headers={'X-API-Key': os.getenv('PLATE_API_KEY', '')}) as client:
            while True:
                valid, frame = capture.read()
                if not valid:
                    break
                frame_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 if is_video else time.monotonic()
                if frame_time + 1e-6 < next_frame:
                    continue
                started = time.monotonic()
                frame = crop_region(frame,roi)
                # Cap size before sharpness scoring: scoring a 2880p frame costs more than the API call.
                scale = min(1,1280/max(frame.shape[:2]))
                if scale < 1:
                    frame = cv2.resize(frame, (round(frame.shape[1]*scale), round(frame.shape[0]*scale)))
                frame, score, sampled, selected_time = best_frame(capture, frame, burst, roi)
                scale = min(1,1280/max(frame.shape[:2]))
                if scale < 1:
                    frame = cv2.resize(frame, (round(frame.shape[1]*scale), round(frame.shape[0]*scale)))
                submit_frame(client, args, frame, score, sampled, started, selected_time, stream_id,
                             'video-cli', video_time=selected_time)
                next_frame = frame_time + args.interval
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()


if __name__ == '__main__':
    main()
