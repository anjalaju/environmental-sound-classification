import csv
from collections import Counter
from pathlib import Path
from tkinter import Tk, filedialog

categories = ("dog", "car_horn", "rain")
split_by_fold = {
    "1": "train",
    "2": "train",
    "3": "train",
    "4": "validation",
    "5": "test",
}

root = Tk()
root.withdraw()
selected_file = filedialog.askopenfilename(
    title="Select esc50.csv from the meta folder",
    filetypes=[("CSV files", "*.csv")],
)
root.destroy()

if not selected_file:
    raise SystemExit("No file selected.")

csv_path = Path(selected_file)
audio_folder = csv_path.parent.parent / "audio"
clips = []

with csv_path.open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    required_columns = {"filename", "category", "fold"}
    if not required_columns.issubset(reader.fieldnames or []):
        raise SystemExit("Please select the original meta/esc50.csv file.")

    for row in reader:
        if row["category"] not in categories:
            continue

        audio_path = audio_folder / row["filename"]
        if not audio_path.is_file():
            raise SystemExit(f"Audio file not found: {audio_path}")

        clips.append({
            "filename": row["filename"],
            "category": row["category"],
            "fold": row["fold"],
            "split": split_by_fold[row["fold"]],
            "audio_path": str(audio_path),
        })

if not clips:
    raise SystemExit("No matching clips found. Check the selected CSV file.")

output_path = Path(__file__).with_name("selected_clips.csv")
with output_path.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["filename", "category", "fold", "split", "audio_path"],
    )
    writer.writeheader()
    writer.writerows(clips)

counts = Counter(clip["category"] for clip in clips)
for category in categories:
    print(f"{category}: {counts[category]}")
print(f"Total clips: {len(clips)}")
print(f"Saved: {output_path}")