def plan_clips(duration, clip_len, stride):
    """Full clips only: clip i is (i*stride, i*stride + clip_len) while it fits inside the video."""
    clips, i = [], 0
    while i * stride + clip_len <= duration + 1e-9:
        clips.append((round(i * stride, 6), round(i * stride + clip_len, 6)))
        i += 1
    return clips
