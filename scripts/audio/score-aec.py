#!/usr/bin/env python3
"""Score annotated AEC recordings; Python 3 + NumPy only.

Mixed mic audio cannot identify near-end speech independently of echo. Double-talk
voice preservation therefore stays unavailable unless --clean-near is supplied.
The exact render_ref stream is NOT on the capture clock; never correlate those
files by equal sample index. --aligned-reference requires a capture-clock track.
"""
import argparse
import json
from pathlib import Path
import numpy as np

RATE = 48000


def pcm(path):
    data = Path(path).read_bytes()
    if len(data) % 2:
        raise ValueError(f"partial s16le sample in {path}")
    return np.frombuffer(data, dtype="<i2").astype(np.float64) / 32767.0


def db_power(x):
    power = float(np.mean(np.square(x)))
    return 10 * np.log10(max(power, 1e-16))


def correlation_delay(raw, reference, max_ms=500):
    # Decimate to 12 kHz for inexpensive delay estimation. This is a diagnostic
    # lag estimate, not a substitute for device timestamps or clean source audio.
    x, y = raw[::4].copy(), reference[::4].copy()
    n = min(len(x), len(y))
    if n < 1200:
        return None
    x, y = x[:n], y[:n]
    x -= x.mean()
    y -= y.mean()
    maximum = min(round(max_ms * 12), n // 2)
    fft_len = 1 << (2 * n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(x, fft_len) * np.conj(np.fft.rfft(y, fft_len)), fft_len)[:maximum + 1]
    xp = np.concatenate(([0.0], np.cumsum(x * x)))
    yp = np.concatenate(([0.0], np.cumsum(y * y)))
    lags = np.arange(maximum + 1)
    denom = np.sqrt(np.maximum((xp[n] - xp[lags]) * yp[n - lags], 1e-30))
    scores = np.abs(corr) / denom
    lag = int(np.argmax(scores))
    if scores[lag] < 0.2:
        return {"delayMs": None, "correlation": float(scores[lag]), "reason": "weak match"}
    return {"delayMs": lag / 12.0, "correlation": float(scores[lag])}


def near_metrics(raw, processed, clean):
    # Align the clean source separately to account for DSP group delay.
    result = {}
    for label, signal in [("raw", raw), ("processed", processed)]:
        match = correlation_delay(signal, clean, max_ms=50)
        if not match or match["delayMs"] is None:
            return None
        lag = round(match["delayMs"] * RATE / 1000)
        source, target = (clean[:-lag], signal[lag:]) if lag else (clean, signal)
        power = float(np.dot(source, source))
        if power < 1e-10:
            return None
        gain = float(np.dot(target, source) / power)
        residual = target - gain * source
        result[label] = {"gainDb": float(20 * np.log10(max(abs(gain), 1e-8))), "residualSnrDb": float(db_power(gain * source) - db_power(residual)), "alignmentMs": match["delayMs"]}
    result["voiceLossDb"] = result["raw"]["gainDb"] - result["processed"]["gainDb"]
    result["snrChangeDb"] = result["processed"]["residualSnrDb"] - result["raw"]["residualSnrDb"]
    return result


def score(raw, processed, labels, reference=None, clean=None):
    if len(raw) != len(processed):
        raise ValueError("raw and processed tracks must have identical sample counts")
    for name, track in [("aligned reference", reference), ("clean near", clean)]:
        if track is not None and len(track) != len(raw):
            raise ValueError(f"{name} must share the capture clock and sample count")
    rows = []
    for segment in labels["segments"]:
        start, end, kind = float(segment["start"]), float(segment["end"]), segment["kind"]
        if kind not in ("echo_only", "near_only", "double_talk", "silence") or not 0 <= start < end <= len(raw) / RATE:
            raise ValueError(f"invalid annotated segment: {segment}")
        a, b = round(start * RATE), round(end * RATE)
        x, y = raw[a:b], processed[a:b]
        row = {"start": start, "end": end, "kind": kind, "rawDbfs": float(db_power(x)), "processedDbfs": float(db_power(y))}
        if kind == "echo_only":
            row["echoReductionDb"] = row["rawDbfs"] - row["processedDbfs"] if row["rawDbfs"] > -70 else None
            row["delay"] = correlation_delay(x, reference[a:b]) if reference is not None else None
        if kind in ("near_only", "double_talk"):
            row["nearEnd"] = near_metrics(x, y, clean[a:b]) if clean is not None else None
            if row["nearEnd"] is None:
                row["limitation"] = "No identifiable clean near-end reference; total mixture attenuation is not voice preservation."
        rows.append(row)
    return {"sampleRate": RATE, "seconds": len(raw) / RATE, "segments": rows, "limitations": ["Human segment labels must exclude transition and warm-up regions.", "Synthetic fixtures do not validate speaker barge-in performance.", "No voice-loss claim is made from unseparated double-talk audio."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("labels", type=Path, help='JSON {"segments":[{"start":2,"end":8,"kind":"echo_only"}]}')
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--aligned-reference", type=Path)
    parser.add_argument("--clean-near", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    completion = json.loads((args.directory / "aec_complete.json").read_text())
    if completion.get("droppedEvents") != 0:
        raise ValueError("unfinished or dropped diagnostic trace cannot be scored")
    if completion.get("referenceDroppedSamples", 0):
        raise ValueError("reference buffer dropped samples; acoustic quality scores would be unreliable")
    result = score(pcm(args.directory / "user_raw.pcm"), pcm(args.processed or args.directory / "user_processed.pcm"), json.loads(args.labels.read_text()), pcm(args.aligned_reference) if args.aligned_reference else None, pcm(args.clean_near) if args.clean_near else None)
    stats_path = (args.processed.parent if args.processed else args.directory) / "aec_stats.jsonl"
    if stats_path.exists():
        stats = [json.loads(line) for line in stats_path.read_text().splitlines() if line.strip()]
        delay = [r["delayMs"] for r in stats if r.get("delayMs") is not None]
        divergence = [r["divergentFilterFraction"] for r in stats if r.get("divergentFilterFraction") is not None]
        result["telemetry"] = {"delayMedianMs": float(np.median(delay)) if delay else None, "delayStdMs": float(np.std(delay)) if delay else None, "divergentFilterFraction": float(np.mean(divergence)) if divergence else None, "referenceDroppedSamples": max((r.get("referenceDroppedSamples", 0) for r in stats), default=0)}
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
