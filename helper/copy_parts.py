#!/usr/bin/env python3
"""
Kopiert Ordner mit bestimmten Teilenummern aus final_dataset/photos und final_dataset/renders
in einen neuen Zielordner.
"""

import shutil
from pathlib import Path

# Teilenummern aus deiner Liste
PART_NUMBERS = [
    "3005", "3004", "3622", "3010", "3001", "3003", "3002", "3009",
    "6215", "4073", "2654", "3020", "3021", "3022", "3023", "3710",
    "3666", "3623", "54200", "3062"
]

BASE = Path("/mnt/c/Users/stanl/Documents/GitHub/DSProjectLEGO/final_dataset")
PHOTOS = BASE / "photos"
RENDERS = BASE / "renders"
TARGET = BASE / "selected_parts"  # Neuer Ordner

def copy_part_folders():
    TARGET.mkdir(exist_ok=True)
    
    for part in PART_NUMBERS:
        # Photos
        src_photos = PHOTOS / part
        dst_photos = TARGET / "photos" / part
        if src_photos.exists() and src_photos.is_dir():
            print(f"Kopiere photos/{part} -> selected_parts/photos/{part}")
            shutil.copytree(src_photos, dst_photos, dirs_exist_ok=True)
        else:
            print(f"  NICHT GEFUNDEN: photos/{part}")
        
        # Renders
        src_renders = RENDERS / part
        dst_renders = TARGET / "renders" / part
        if src_renders.exists() and src_renders.is_dir():
            print(f"Kopiere renders/{part} -> selected_parts/renders/{part}")
            shutil.copytree(src_renders, dst_renders, dirs_exist_ok=True)
        else:
            print(f"  NICHT GEFUNDEN: renders/{part}")
    
    print(f"\nFertig! Zielordner: {TARGET}")

if __name__ == "__main__":
    copy_part_folders()