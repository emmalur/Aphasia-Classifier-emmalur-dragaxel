from pathlib import Path
import subprocess

# Point to directory containing wavs
directory = Path("")

for file_path in directory.glob("*.wav"):
    subprocess.run(["mkdir", str(directory) + "/" + file_path.stem])

    # list of tuples containing (start, end) timestamps
    timestamps = []
    with open(f"{str(directory)}/{file_path.stem}.cha", "r", encoding="utf-8") as in_file:
        lines = in_file.read().splitlines()
        for line in lines:
            # Get all the starting and ending timestamps for PAR
            if line[:4] == "*PAR":
                # Search for timestamp
                timeline = line.split("\x15")
                if len(timeline) < 2:
                    continue
                start, end = timeline[1].split("_")
                timestamps.append((int(start), int(end)))

    count = 0
    for timestamp in timestamps:
        # Need to convert timestamps to ffmpeg style
        start_ms, end_ms = timestamp
        start = f"{start_ms / 1000:.3f}"
        duration = f"{(end_ms - start_ms) / 1000:.3f}"

        cmd = ["ffmpeg", "-ss", start, "-i", file_path, "-t", duration,
        "-vn", "-c:a", "copy", f"{str(directory)}/{file_path.stem}/PAR{count:06d}.wav"]
        subprocess.run(cmd)
        count += 1