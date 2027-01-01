def plan_clips(duration, clip_len, stride, cover_tail=True):
    eps = 1e-9
    if duration <= 0:
        return []
    if duration < clip_len - eps:
        return [(0.0, round(duration, 6))]
    clips, i = [], 0
    while i * stride + clip_len <= duration + eps:
        clips.append((round(i * stride, 6), round(i * stride + clip_len, 6)))
        i += 1
    if cover_tail and clips and clips[-1][1] < duration - eps:
        start = round(duration - clip_len, 6)
        if start > clips[-1][0] + eps:
            clips.append((start, round(duration, 6)))
    return clips
