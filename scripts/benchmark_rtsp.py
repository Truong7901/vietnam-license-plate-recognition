"""Measure RTSP decode + detector/OCR pipeline latency and memory on this PC.

Times PlateEngine.predict() only (detector on PLATE_DEVICE, OCR on its configured
providers, incl. Adaptive Gamma + CLAHE per crop); decode is timed separately.
Frames without a plate do not exercise OCR — check detections/ocr_frames in output.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS',
                      'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|probesize;65536|analyzeduration;0')


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {'mean_ms': round(statistics.fmean(values), 2),
            'p50_ms': round(ordered[len(ordered) // 2], 2),
            'p95_ms': round(ordered[min(len(ordered) - 1, math.ceil(.95 * len(ordered)) - 1)], 2),
            'min_ms': round(ordered[0], 2), 'max_ms': round(ordered[-1], 2),
            'implied_fps': round(1000 / statistics.fmean(values), 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=os.getenv('PLATE_RTSP_URL', 'rtsp://127.0.0.1:8554/camera'))
    parser.add_argument('--device', default=os.getenv('PLATE_DEVICE', '0'))
    parser.add_argument('--frames', type=int, default=60)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--confidence', type=float, default=.35)
    parser.add_argument('--max-size', type=int, default=1280, help='0 = no downscale (native frame to detector)')
    parser.add_argument('--out', default='reports/rtsp_benchmark.json')
    args = parser.parse_args()

    import cv2
    import torch
    from recognition import PlateEngine

    engine = PlateEngine(device=args.device)
    capture = cv2.VideoCapture(args.source, cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        raise SystemExit(f'Cannot open source: {args.source}')
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    codec = capture.getBackendName()
    decode_ms, predict_ms, detections_total, ocr_frames = [], [], 0, 0
    plates_seen = []
    try:
        for index in range(args.warmup + args.frames):
            start = time.perf_counter()
            ok, frame = capture.read()
            decode_done = time.perf_counter()
            if not ok:
                print(f'frame {index}: decode failed, stream ended')
                break
            # Mirror scripts/camera.py: frames are capped at 1280px before POST /api/recognize.
            scale = min(1, args.max_size / max(frame.shape[:2])) if args.max_size else 1
            if scale < 1:
                frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
            result = engine.predict(frame, confidence=args.confidence)
            done = time.perf_counter()
            if index >= args.warmup:
                decode_ms.append((decode_done - start) * 1000)
                predict_ms.append((done - decode_done) * 1000)
                detections_total += len(result)
                ocr_frames += bool(result)
                plates_seen += [item['plate'] for item in result if item.get('plate')]
    finally:
        capture.release()

    rss_mb = None
    try:
        import psutil
        rss_mb = round(psutil.Process().memory_info().rss / 1024**2, 1)
    except Exception:
        pass
    report = {
        'source': args.source if not args.source.startswith('rtsp://') or '@' not in args.source else 'rtsp://<redacted>',
        'backend': codec, 'frame': f'{width}x{height} native, predict max_size={args.max_size or "native"}', 'device': engine.device,
        'ocr_providers': engine.ocr_providers, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'frames_measured': len(predict_ms), 'detections_total': detections_total, 'frames_with_plate': ocr_frames,
        'plates_seen_unique': sorted(set(plates_seen))[:20],
        'decode_ms': stats(decode_ms), 'pipeline_ms': stats(predict_ms),
        'process_rss_mb': rss_mb,
        'torch_cuda_allocated_mb': round(torch.cuda.memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else None,
        'torch_cuda_peak_mb': round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else None,
        'note': 'predict includes detector + per-crop enhance_crop (Gamma+CLAHE) + OCR; excludes decode/HTTP/storage. '
                + ('OCR was exercised.' if ocr_frames else 'WARNING: no plate in measured frames; OCR not exercised.'),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = Path(args.out)
    if out.parent.name == 'reports':
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
