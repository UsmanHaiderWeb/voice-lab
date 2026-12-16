import sys, os, re, glob, time, json
import torch, torchaudio as ta
from chatterbox.tts import ChatterboxTTS
from align import align_words

MOODS = {
    'neutral': dict(exaggeration=0.5, cfg_weight=0.5, temperature=0.8),
    'calm': dict(exaggeration=0.3, cfg_weight=0.55, temperature=0.7),
    'hype': dict(exaggeration=1.1, cfg_weight=0.3, temperature=0.9),
    'urgent': dict(exaggeration=0.85, cfg_weight=0.4, temperature=0.85),
    'serious': dict(exaggeration=0.45, cfg_weight=0.35, temperature=0.75),
    'sad': dict(exaggeration=0.4, cfg_weight=0.25, temperature=0.75),
    'whisper': dict(exaggeration=0.25, cfg_weight=0.3, temperature=0.6),
    'confident': dict(exaggeration=0.65, cfg_weight=0.45, temperature=0.8),
}

def parse(path):
    meta, lines = {}, []
    for raw in open(path, encoding='utf-8').read().splitlines():
        s = raw.strip()
        if not s or s.startswith('#'):
            continue
        if s == '|':
            lines.append(('|', '', {}))
            continue
        m = re.match(r'^(\w+):\s*(.+)$', s)
        if m and not s.startswith('['):
            meta[m.group(1)] = m.group(2)
            continue
        m = re.match(r'^\[([^\]]+)\]\s*(.+)$', s)
        tags = m.group(1).split() if m else ['neutral']
        text = m.group(2) if m else s
        opts = dict(MOODS.get(tags[0], MOODS['neutral']))
        for t in tags[1:]:
            k, _, v = t.partition('=')
            if k in ('exaggeration', 'cfg_weight', 'temperature'):
                opts[k] = float(v)
        lines.append((tags[0], text, opts))
    return meta, lines

def trim(w, sr, th=0.01, pad=0.03):
    a = w.abs().squeeze(0)
    idx = (a > th).nonzero()
    if len(idx) == 0:
        return w
    i0, i1 = max(0, int(idx[0]) - int(pad * sr)), min(a.shape[0], int(idx[-1]) + int(pad * sr))
    return w[:, i0:i1]

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 2)
t0 = time.time()
model = ChatterboxTTS.from_pretrained(device='cpu')
print(f'model loaded in {time.time() - t0:.0f}s, threads {torch.get_num_threads()}', flush=True)
report = []
for job in sorted(glob.glob(os.path.join(src, '*.txt'))):
    name = os.path.splitext(os.path.basename(job))[0]
    meta, lines = parse(job)
    refs = [r.strip() for r in meta.get('ref', 'none').split(',')]
    gap, brk = float(meta.get('gap', 0.12)), float(meta.get('beat', 0.3))
    for ref in refs:
        rtag = 'default' if ref == 'none' else os.path.splitext(os.path.basename(ref))[0]
        full, timing, pos, idx = [], [], 0.0, 0
        for mood, text, opts in lines:
            if mood == '|':
                full.append(torch.zeros(1, int(brk * model.sr))); pos += brk
                continue
            torch.manual_seed(int(meta.get('seed', 7)) + idx)
            t1 = time.time()
            kw = dict(opts)
            if ref != 'none':
                kw['audio_prompt_path'] = ref
            wav = trim(model.generate(text, **kw), model.sr)
            dur = wav.shape[-1] / model.sr
            f = os.path.join(out, f'{name}_{idx:02d}_{mood}_{rtag}.wav')
            ta.save(f, wav, model.sr)
            took = time.time() - t1
            entry = dict(i=idx, start=round(pos, 3), dur=round(dur, 3), mood=mood, text=text)
            if meta.get('words', 'yes') == 'yes':
                entry['words'] = [dict(w=x['w'], start=round(pos + x['start'], 3), end=round(pos + x['end'], 3)) for x in align_words(wav, model.sr, text)]
            timing.append(entry)
            full += [wav, torch.zeros(1, int(gap * model.sr))]; pos += dur + gap
            report.append(dict(file=os.path.basename(f), mood=mood, ref=rtag, text=text, opts=opts, audio_s=round(dur, 2), render_s=round(took, 1)))
            print(f'{os.path.basename(f)}  audio {dur:.1f}s  render {took:.1f}s', flush=True)
            idx += 1
        if meta.get('full', 'no') == 'yes':
            y = torch.cat(full, dim=1)
            ta.save(os.path.join(out, f'{name}_FULL_{rtag}.wav'), y / y.abs().max() * 0.95, model.sr)
            json.dump(timing, open(os.path.join(out, f'{name}_lines_{rtag}.json'), 'w'), indent=1)
json.dump(report, open(os.path.join(out, 'report.json'), 'w'), indent=1)
print(f'total {time.time() - t0:.0f}s', flush=True)
