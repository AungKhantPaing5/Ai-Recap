#!/usr/bin/env python3
"""
RecapAI • မြန်မာ — Zero-Drift AI Voiceover & Movie Subtitle Engine (v4.7)
- Dynamic pixel-based line wrapping: ZERO left/right clipping on 4:3, 16:9, 9:16, 1:1
- Removes tofu-box emojis/unsupported symbols before ASS rendering
- Custom subtitle font scale (0.6x - 2.4x) and color (white / yellow)
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import wave
import edge_tts

MYANMAR_COMBINING = set(
    list(range(0x102B, 0x103F))
    + list(range(0x1056, 0x105A))
    + list(range(0x105E, 0x1061))
    + list(range(0x1062, 0x1065))
    + list(range(0x1067, 0x106E))
    + list(range(0x1071, 0x1075))
    + list(range(0x1082, 0x108E))
    + [0x108F, 0x109A, 0x109B, 0x109C, 0x109D, 0x200C, 0x200D]
)
VIRAMA = 0x1039

# Strip emojis / replacement chars that render as tofu boxes in Noto Sans Myanmar
TOFU_CHAR_RE = re.compile(r"[\uFFFD\u2600-\u27BF\U00010000-\U0010FFFF]")


def sanitize_sub_text(text: str) -> str:
    s = TOFU_CHAR_RE.sub("", str(text or ""))
    return " ".join(s.strip().split())


def split_graphemes(text: str):
    clusters = []
    for ch in text:
        code = ord(ch)
        if clusters and (
            code in MYANMAR_COMBINING
            or (len(clusters[-1]) > 0 and ord(clusters[-1][-1]) == VIRAMA)
        ):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def wrap_line_clusters(text: str, max_clusters: int):
    clean = sanitize_sub_text(text)
    if not clean:
        return []

    words = clean.split(" ")
    lines, curr, curr_len = [], "", 0

    for w in words:
        w_clusters = split_graphemes(w)
        w_len = len(w_clusters)

        if curr and (curr_len + 1 + w_len <= max_clusters):
            curr = f"{curr} {w}"
            curr_len += 1 + w_len
        elif not curr and w_len <= max_clusters:
            curr = w
            curr_len = w_len
        else:
            if curr:
                lines.append(curr)
                curr, curr_len = "", 0
            if w_len <= max_clusters:
                curr, curr_len = w, w_len
            else:
                idx = 0
                while idx < w_len:
                    chunk = "".join(w_clusters[idx : idx + max_clusters])
                    if idx + max_clusters < w_len:
                        lines.append(chunk)
                    else:
                        curr = chunk
                        curr_len = len(w_clusters[idx : idx + max_clusters])
                    idx += max_clusters

    if curr:
        lines.append(curr)
    return lines


def build_subtitle_cards(text: str, max_clusters_per_line: int, max_lines_per_card: int = 2):
    lines = wrap_line_clusters(text, max_clusters_per_line)
    return [lines[i : i + max_lines_per_card] for i in range(0, len(lines), max_lines_per_card)]


def fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3600000
    m = (ms_total % 3600000) // 60000
    s = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_vtt_time(seconds: float) -> str:
    return fmt_srt_time(seconds).replace(",", ".")


def fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360000
    m = (cs_total % 360000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ass(text: str) -> str:
    return text.replace("{", "(").replace("}", ")")


def get_layout_metrics(aspect_ratio: str, src_w: int = 1280, src_h: int = 720, font_scale: float = 1.35):
    scale = max(0.6, min(2.4, float(font_scale or 1.35)))

    if aspect_ratio in ("9:16", "9:16_crop"):
        play_x, play_y, base_font, margin_v, margin_lr = 720, 1280, 32, 210, 36
    elif aspect_ratio == "1:1":
        play_x, play_y, base_font, margin_v, margin_lr = 1080, 1080, 40, 85, 48
    elif aspect_ratio == "original" and src_w > 0 and src_h > 0:
        play_x, play_y = src_w, src_h
        if src_h > src_w:
            base_font = max(28, int(round(src_w * 0.046)))
            margin_v = max(55, int(round(src_h * 0.13)))
            margin_lr = max(24, int(round(src_w * 0.05)))
        else:
            # Works cleanly for BOTH 4:3 (640x480) and 16:9 (1280x720 / 1920x1080)
            base_font = max(24, int(round(src_h * 0.055)))
            margin_v = max(20, int(round(src_h * 0.055)))
            margin_lr = max(26, int(round(src_w * 0.05)))
    else:
        play_x, play_y, base_font, margin_v, margin_lr = 1280, 720, 40, 42, 54

    font_size = max(18, int(round(base_font * scale)))

    # Pixel-accurate cluster budget so bold Noto Sans Myanmar NEVER clips off edges
    usable_px = max(220, play_x - (margin_lr * 2))
    avg_cluster_px = max(12.0, font_size * 0.80)
    max_clusters = max(10, int(usable_px / avg_cluster_px))
    return play_x, play_y, font_size, margin_v, margin_lr, max_clusters


def write_subtitle_files(job_dir: str, sub_cues, play_x: int, play_y: int, font_size: int, margin_v: int, margin_lr: int, sub_color: str = "white"):
    srt_path = os.path.join(job_dir, "subs.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for cue in sub_cues:
            f.write(f"{cue['index']}\n")
            f.write(f"{fmt_srt_time(cue['start'])} --> {fmt_srt_time(cue['end'])}\n")
            f.write("\n".join(cue["lines"]) + "\n\n")

    vtt_path = os.path.join(job_dir, "subs.vtt")
    with open(vtt_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for cue in sub_cues:
            f.write(f"{fmt_vtt_time(cue['start'])} --> {fmt_vtt_time(cue['end'])}\n")
            f.write("\n".join(cue["lines"]) + "\n\n")

    primary_color = "&H0000EAFF" if sub_color == "yellow" else "&H00FFFFFF"
    outline_px = max(2.2, round(font_size * 0.082, 1))
    shadow_px = max(1.0, round(font_size * 0.038, 1))
    ass_path = os.path.join(job_dir, "subs.ass")
    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_x}
PlayResY: {play_y}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Myanmar,{font_size},{primary_color},&H0000FFFF,&H00101010,&H96000000,-1,0,0,0,100,100,0,0,1,{outline_px},{shadow_px},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_header)
        for cue in sub_cues:
            text_ass = r"\N".join(escape_ass(line) for line in cue["lines"])
            f.write(
                f"Dialogue: 0,{fmt_ass_time(cue['start'])},{fmt_ass_time(cue['end'])},Default,,0,0,0,,{text_ass}\n"
            )


def wav_duration(wav_path: str) -> float:
    with wave.open(wav_path, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate() or 44100)


def mp3_to_trimmed_wav(mp3_path: str, wav_path: str):
    trimmed_tmp = wav_path + ".trim.wav"
    try:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", mp3_path,
                "-af",
                "silenceremove=start_periods=1:start_duration=0:start_threshold=-42dB,"
                "areverse,"
                "silenceremove=start_periods=1:start_duration=0:start_threshold=-42dB,"
                "areverse,"
                "apad=pad_dur=0.14",
                "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
                trimmed_tmp,
            ],
            check=True,
        )
        if os.path.exists(trimmed_tmp) and wav_duration(trimmed_tmp) >= 0.35:
            os.replace(trimmed_tmp, wav_path)
            return
    except Exception:
        pass
    finally:
        if os.path.exists(trimmed_tmp):
            try:
                os.remove(trimmed_tmp)
            except OSError:
                pass

    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", mp3_path,
            "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
            wav_path,
        ],
        check=True,
    )


async def synthesize_segment(text: str, voice: str, rate: str, out_path: str):
    last_err = None
    for attempt in range(3):
        try:
            communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
            await communicate.save(out_path)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
                return
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"TTS failed for segment: {last_err}")


async def main():
    if len(sys.argv) < 5:
        print("Usage: tts_engine.py <job_dir> <voice|__SUBS_ONLY__> <rate> <aspect_ratio> [src_w] [src_h] [font_scale] [sub_color]", file=sys.stderr)
        sys.exit(1)

    job_dir, voice, rate, aspect_ratio = sys.argv[1:5]
    src_w = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5].isdigit() else 1280
    src_h = int(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6].isdigit() else 720
    try:
        font_scale = float(sys.argv[7]) if len(sys.argv) > 7 else 1.35
    except ValueError:
        font_scale = 1.35
    sub_color = sys.argv[8].strip().lower() if len(sys.argv) > 8 and sys.argv[8] else "white"

    with open(os.path.join(job_dir, "segments.json"), "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    normalized = []
    for item in raw_items:
        if isinstance(item, dict):
            txt = sanitize_sub_text(item.get("text", ""))
            if txt:
                normalized.append({
                    "text": txt,
                    "start": float(item["start"]) if item.get("start") is not None else None,
                    "end": float(item["end"]) if item.get("end") is not None else None,
                })
        else:
            txt = sanitize_sub_text(item)
            if txt:
                normalized.append({"text": txt, "start": None, "end": None})

    play_x, play_y, font_size, margin_v, margin_lr, max_clusters = get_layout_metrics(
        aspect_ratio, src_w, src_h, font_scale
    )

    if voice == "__SUBS_ONLY__":
        sub_cues = []
        last_end = 0.0
        for seg in normalized:
            s = seg["start"] if seg["start"] is not None else last_end
            e = seg["end"] if seg["end"] is not None else (s + 3.0)
            s = max(0.0, s)
            if s < last_end:
                s = last_end
            e = max(s + 0.35, e)
            last_end = e

            cards = build_subtitle_cards(seg["text"], max_clusters, max_lines_per_card=2)
            if not cards:
                continue

            span = e - s
            weights = [max(1, len(split_graphemes(" ".join(c)))) for c in cards]
            total_w = float(sum(weights))
            sub_cursor = s
            for c_idx, card_lines in enumerate(cards):
                portion = (weights[c_idx] / total_w) * span
                c_start = sub_cursor
                c_end = e if c_idx == len(cards) - 1 else (sub_cursor + portion)
                sub_cursor = c_end
                sub_cues.append({
                    "index": len(sub_cues) + 1,
                    "start": c_start,
                    "end": c_end,
                    "lines": card_lines,
                })

        write_subtitle_files(job_dir, sub_cues, play_x, play_y, font_size, margin_v, margin_lr, sub_color)
        print(json.dumps({
            "mode": "subs_only",
            "totalDuration": round(last_end, 4),
            "segmentCount": len(normalized),
            "subtitleCount": len(sub_cues),
            "fontSize": font_size,
            "maxClusters": max_clusters,
        }))
        return

    if not normalized:
        raise ValueError("No valid script segments provided.")

    wav_files, timeline, sub_cues = [], [], []
    sample_cursor, sample_rate = 0, 44100

    for idx, seg in enumerate(normalized):
        seg_mp3 = os.path.join(job_dir, f"seg_{idx:04d}.mp3")
        seg_wav = os.path.join(job_dir, f"seg_{idx:04d}.wav")
        await synthesize_segment(seg["text"], voice, rate, seg_mp3)
        mp3_to_trimmed_wav(seg_mp3, seg_wav)

        with wave.open(seg_wav, "rb") as wf:
            nframes = wf.getnframes()
            sample_rate = wf.getframerate()

        audio_start = sample_cursor / float(sample_rate)
        audio_dur = nframes / float(sample_rate)
        audio_end = (sample_cursor + nframes) / float(sample_rate)
        sample_cursor += nframes

        wav_files.append(seg_wav)
        timeline.append({
            "index": idx,
            "sceneStart": seg["start"],
            "sceneEnd": seg["end"],
            "audioStart": round(audio_start, 4),
            "audioEnd": round(audio_end, 4),
            "audioDur": round(audio_dur, 4),
            "text": seg["text"],
        })

        cards = build_subtitle_cards(seg["text"], max_clusters, max_lines_per_card=2)
        if cards:
            speech_span = max(0.25, audio_dur - 0.10)
            weights = [max(1, len(split_graphemes(" ".join(c)))) for c in cards]
            total_w = float(sum(weights))
            sub_cursor = audio_start
            for c_idx, card_lines in enumerate(cards):
                portion = (weights[c_idx] / total_w) * speech_span
                c_start = sub_cursor
                c_end = audio_end if c_idx == len(cards) - 1 else (sub_cursor + portion)
                sub_cursor = c_end
                sub_cues.append({
                    "index": len(sub_cues) + 1,
                    "start": c_start,
                    "end": c_end,
                    "lines": card_lines,
                })

        try:
            os.remove(seg_mp3)
        except OSError:
            pass

    master_wav = os.path.join(job_dir, "voice_master.wav")
    with wave.open(master_wav, "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sample_rate)
        for wf_path in wav_files:
            with wave.open(wf_path, "rb") as in_wf:
                out_wf.writeframes(in_wf.readframes(in_wf.getnframes()))
            try:
                os.remove(wf_path)
            except OSError:
                pass

    voice_mp3_path = os.path.join(job_dir, "voice.mp3")
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", master_wav,
            "-c:a", "libmp3lame", "-b:a", "128k",
            voice_mp3_path,
        ],
        check=True,
    )

    write_subtitle_files(job_dir, sub_cues, play_x, play_y, font_size, margin_v, margin_lr, sub_color)

    print(json.dumps({
        "mode": "voiceover",
        "totalDuration": round(sample_cursor / float(sample_rate), 4),
        "segmentCount": len(timeline),
        "subtitleCount": len(sub_cues),
        "fontSize": font_size,
        "maxClusters": max_clusters,
        "timeline": timeline,
        "masterWav": master_wav,
    }))


if __name__ == "__main__":
    asyncio.run(main())
