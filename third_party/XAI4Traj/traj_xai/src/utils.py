import csv
import hashlib
import os
from datetime import datetime

import psutil


def generate_unique_name(traj_points):
    try:
        traj_hash = hashlib.md5(str(traj_points).encode()).hexdigest()
        return f"traj_{traj_hash[:8]}"
    except Exception as e:
        print(f"Error generating unique name: {e}")
        return "traj_error"


def check_ram_and_log(ram_limit=28, log_dir="logs"):
    os.makedirs(log_dir, exist_ok=True)
    ram_usage = psutil.virtual_memory().percent
    total_ram = psutil.virtual_memory().total / (1024**3)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    log_message = f"{timestamp} - Total RAM: {total_ram:.2f} GB | Used: {ram_usage}%\n"
    log_file = os.path.join(log_dir, "ram_usage_log.txt")
    with open(log_file, "a") as f:
        f.write(log_message)

    print(log_message.strip())
    return ram_usage > ram_limit


def save_result_row(row, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    existing_rows = set()

    if os.path.exists(file_path):
        with open(file_path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for existing_row in reader:
                existing_rows.add(tuple(existing_row))
    else:
        with open(file_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "traj_name", "change", "precision_score"])

    if tuple(row) in existing_rows:
        print(f"[INFO] Row already exists in {file_path}: {row}")
        return

    with open(file_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)
        print(f"[INFO] Row saved to {file_path}: {row}")
