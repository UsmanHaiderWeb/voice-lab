import sys, re, json
import torch, torchaudio as ta

_M = {}

def _load():
    if not _M:
        b = ta.pipelines.MMS_FA
        _M.update(b=b, model=b.get_model(with_star=False).eval(), tok=b.get_tokenizer(), al=b.get_aligner())
    return _M

def _norm(w):
    return re.sub(r"[^a-z']", '', w.lower().replace('’', "'"))

def _even(words, dur):
    n = sum(max(1, len(w)) for w in words) or 1
    out, t = [], 0.0
    for w in words:
        d = dur * max(1, len(w)) / n
        out.append(dict(w=w, start=round(t, 3), end=round(t + d, 3)))
        t += d
    return out

def align_words(wav, sr, text):
    words = text.split()
    if not words:
        return []
    if text.startswith('@'):
        return _even(words, wav.shape[-1] / sr)
    m = _load()
    keep = [(w, _norm(w)) for w in words]
    keep = [(w, n) for w, n in keep if n]
    if not keep:
        return _even(words, wav.shape[-1] / sr)
    x = wav.mean(0, keepdim=True) if wav.dim() == 2 else wav.unsqueeze(0)
    x = ta.functional.resample(x, sr, m['b'].sample_rate)
    with torch.inference_mode():
        em, _ = m['model'](x)
        spans = m['al'](em[0], m['tok']([n for _, n in keep]))
    ratio = x.shape[1] / em.shape[1] / m['b'].sample_rate
    return [dict(w=w, start=round(s[0].start * ratio, 3), end=round(s[-1].end * ratio, 3)) for (w, _), s in zip(keep, spans)]

def align_lines(audio, lines):
    wav, sr = ta.load(audio)
    for ln in lines:
        a, b = int(ln['start'] * sr), int((ln['start'] + ln['dur']) * sr)
        ws = align_words(wav[:, a:b], sr, ln['text'])
        ln['words'] = [dict(w=x['w'], start=round(ln['start'] + x['start'], 3), end=round(ln['start'] + x['end'], 3)) for x in ws]
    return lines

if __name__ == '__main__':
    audio, lines_in, out = sys.argv[1], sys.argv[2], sys.argv[3]
    L = align_lines(audio, json.load(open(lines_in, encoding='utf-8')))
    json.dump(L, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'aligned {sum(len(l["words"]) for l in L)} words in {len(L)} lines')
