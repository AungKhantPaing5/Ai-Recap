#!/usr/bin/env python3
import json
import os
import sys
from faster_whisper import WhisperModel

try:
    from faster_whisper import BatchedInferencePipeline
except ImportError:
    BatchedInferencePipeline = None


def clamp_cue(buf):
    if not buf:
        return None
    src = " ".join(x["text"] for x in buf).strip()
    if not src:
        return None
    s = max(0.0, float(buf[0]["start"]))
    raw_e = float(buf[-1]["end"])
    word_count = max(1, len(src.split()))
    max_dur = max(2.2, min(6.5, word_count * 0.65 + 1.5))
    e = min(raw_e, s + max_dur)
    e = max(s + 0.30, e)
    return {"start": round(s, 2), "end": round(e, 2), "src": src}


def build_cues_from_words(words):
    cues = []
    buf = []
    for w in words:
        word_text = (w.word or "").strip()
        if not word_text:
            continue
        w_start = max(0.0, float(w.start))
        w_end = max(w_start + 0.08, min(float(w.end), w_start + 1.6))

        if buf:
            prev_end = buf[-1]["end"]
            prev_text = buf[-1]["text"]
            cue_dur = w_end - buf[0]["start"]
            gap = w_start - prev_end
            ends_sentence = prev_text.endswith((".", "!", "?", "。", "！", "？"))
            if (
                gap >= 0.48
                or len(buf) >= 11
                or cue_dur >= 4.2
                or (ends_sentence and (len(buf) >= 2 or (prev_end - buf[0]["start"]) >= 0.85))
            ):
                cue = clamp_cue(buf)
                if cue:
                    cues.append(cue)
                buf = []
        buf.append({"start": w_start, "end": w_end, "text": word_text})

    cue = clamp_cue(buf)
    if cue:
        cues.append(cue)
    return cues


def main():
    if len(sys.argv) < 3:
        print("Usage: whisper_align.py <audio_wav_path> <output_json_path> [model_size] [language]", file=sys.stderr)
        sys.exit(1)

    audio_path = sys.argv[1]
    out_json = sys.argv[2]
    model_size = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else "base"
    lang_in = sys.argv[4] if len(sys.argv) > 4 else "auto"
    lang_arg = None if (not lang_in or lang_in == "auto") else lang_in

    # Use faster & sharper English-only models automatically for English movies
    effective_model = model_size
    if lang_arg == "en" and model_size in ("tiny", "base", "small"):
        effective_model = f"{model_size}.en"

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    cache_dir = os.environ.get("WHISPER_CACHE_DIR", "/app/data/whisper_cache")
    os.makedirs(cache_dir, exist_ok=True)

    print("STATUS loading_model", flush=True)
    threads = max(1, os.cpu_count() or 4)
    model = WhisperModel(
        effective_model,
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        download_root=cache_dir,
    )

    print("STATUS transcribing", flush=True)
    vad_params = {
        "threshold": 0.28,
        "min_speech_duration_ms": 120,
        "min_silence_duration_ms": 280,
        "speech_pad_ms": 300,
    }

    use_batched = False
    if BatchedInferencePipeline is not None:
        try:
            batched = BatchedInferencePipeline(model=model)
            segments_gen, info = batched.transcribe(
                audio_path,
                language=lang_arg,
                batch_size=8,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=True,
                vad_parameters=vad_params,
                word_timestamps=True,
                no_speech_threshold=0.78,
                log_prob_threshold=-1.1,
                compression_ratio_threshold=2.4,
            )
            use_batched = True
        except Exception as exc:
            print(f"Batched fallback: {exc}", file=sys.stderr, flush=True)

    if not use_batched:
        segments_gen, info = model.transcribe(
            audio_path,
            language=lang_arg,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            vad_filter=True,
            vad_parameters=vad_params,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.78,
            log_prob_threshold=-1.1,
            compression_ratio_threshold=2.4,
        )

    total_dur = max(1.0, float(getattr(info, "duration", 0.0) or 1.0))
    all_cues = []
    last_reported_pct = -1

    for seg in segments_gen:
        pct = min(100, int((float(seg.end) / total_dur) * 100))
        if pct >= last_reported_pct + 2:
            last_reported_pct = pct
            print(f"PROGRESS {pct}", flush=True)

        built = build_cues_from_words(seg.words) if getattr(seg, "words", None) else []
        if built:
            all_cues.extend(built)
        else:
            txt = (seg.text or "").strip()
            if txt:
                s = max(0.0, float(seg.start))
                wc = max(1, len(txt.split()))
                max_dur = max(2.2, min(6.5, wc * 0.65 + 1.5))
                e = max(s + 0.35, min(float(seg.end), s + max_dur))
                all_cues.append({"start": round(s, 2), "end": round(e, 2), "src": txt})

    cleaned = []
    repeat_streak = 0
    for c in all_cues:
        txt = c["src"].strip()
        if not txt:
            continue
        if cleaned and txt.lower() == cleaned[-1]["src"].lower():
            repeat_streak += 1
            if repeat_streak >= 2:
                continue
        else:
            repeat_streak = 0

        s = max(0.0, float(c["start"]))
        e = max(s + 0.25, float(c["end"]))
        if cleaned and s < cleaned[-1]["end"]:
            if s > cleaned[-1]["start"] + 0.25:
                cleaned[-1]["end"] = round(max(cleaned[-1]["start"] + 0.25, s - 0.02), 2)
            else:
                s = cleaned[-1]["end"]
                e = max(s + 0.25, e)
        cleaned.append({
            "id": len(cleaned),
            "start": round(s, 2),
            "end": round(e, 2),
            "src": txt,
        })

    result = {
        "language": getattr(info, "language", lang_arg or "unknown"),
        "modelUsed": effective_model,
        "batched": use_batched,
        "duration": round(total_dur, 2),
        "cueCount": len(cleaned),
        "cues": cleaned,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("PROGRESS 100", flush=True)
    print(f"DONE {len(cleaned)}", flush=True)


if __name__ == "__main__":
    main()
