def probe(video):
    """Stand-in for ffprobe: a video here is a dict with path, duration (seconds) and fps."""
    return {"duration": float(video["duration"]), "fps": float(video["fps"])}
