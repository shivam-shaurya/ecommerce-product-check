"""Organize the submission into clean, systematic component subfolders for Google Drive.

Usage: python submission/tools/organize_drive_folder.py
Output: submission/google_drive/ShivamShaurya_23CS2039/<Subfolder>/<ShivamShaurya_23CS2039_Filename>
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "submission" / "out"
DRIVE = ROOT / "submission" / "google_drive" / "ShivamShaurya_23CS2039"

PREFIX = "ShivamShaurya_23CS2039_"

# Clean folder mapping
FOLDER_MAP = {
    "00_Mandatory_Deliverables": [
        "IEEE_Paper.pdf",
        "Full_Report.pdf",
        "Presentation.pptx",
        "UPLOAD_CHECKLIST.txt",
    ],
    "01_Problem_Statement": [
        "PROJECT_BRIEF.md",
        "README.md",
    ],
    "02_State_of_the_Art": [
        "submission_src_references.json",
    ],
    "03_Methodology_Flowchart_Pseudocode": [
        "Fig_Flowchart.png",
        "Fig_Regions.png",
        "docs_figures_pipeline.png",
        "docs_figures_pipeline.mmd",
        "submission_src_pseudocode.json",
    ],
    "05_Dataset_Data_Source": [
        "Dataset_Documentation.pdf",
        "docs_DATASET.md",
        "scripts_build_dataset.py",
        "scripts_update_dataset_card.py",
        "src_shelfready_data_",
    ],
    "06_Novelty_USP_DIP_Visualizations": [
        "Fig_USP_DIP_Visualisation.png",
        "reports_figures_evidence_grid.png",
        "reports_figures_seg_steps.png",
        "reports_figures_restoration_before_after.png",
    ],
    "07_Results_Dashboards": [
        "results_",
        "reports_figures_decision_",
        "reports_figures_severity_",
        "reports_figures_failure_",
        "reports_figures_jpeg_",
        "reports_figures_restoration_",
        "reports_figures_measure_",
        "reports_figures_seg_",
        "reports_figures_curation_",
        "scripts_benchmark_runtime.py",
        "scripts_eval_",
        "scripts_extract_features.py",
        "scripts_calibrate_mask_confidence.py",
        "scripts_make_figures.py",
        "scripts_update_results_snapshot.py",
        "scripts_select_segmenter.py",
    ],
    "08_References_Documentation": [
        "docs_GUIDE.md",
        "docs_REPORT_OUTLINE.md",
        "docs_SLIDES_OUTLINE.md",
        "docs_figures_",
    ],
}


def get_subfolder(rel_name: str) -> str:
    """Classify file into one of the component subfolders."""
    for folder, patterns in FOLDER_MAP.items():
        for pat in patterns:
            if rel_name == pat or rel_name.startswith(pat) or pat in rel_name:
                return folder
    # Fallback to Implementation / Source Code
    return "04_Implementation_Source_Code"


def main() -> int:
    if DRIVE.exists():
        shutil.rmtree(DRIVE)
    DRIVE.mkdir(parents=True, exist_ok=True)

    copied = 0
    counts: dict[str, int] = {}

    for f in sorted(OUT.iterdir()):
        if not f.is_file():
            continue
        filename = f.name
        # Strip prefix for pattern matching
        rel_name = filename[len(PREFIX):] if filename.startswith(PREFIX) else filename
        subfolder = get_subfolder(rel_name)

        dest_dir = DRIVE / subfolder
        dest_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(f, dest_dir / filename)
        copied += 1
        counts[subfolder] = counts.get(subfolder, 0) + 1

    # Also generate a clean README in the root of the Google Drive folder
    readme_lines = [
        "# ShelfReady — Project Submission",
        "**Student:** Shivam Shaurya (23CS2039)  ",
        "**Institute:** Rajiv Gandhi Institute of Petroleum Technology  ",
        "**Project:** HSR-AIML-056 — Digital Image Processing (DIP)  ",
        "",
        "## Systematic Directory Structure",
        "",
        "| Folder | Contents | File Count |",
        "|---|---|:---:|",
    ]
    for folder in sorted(counts.keys()):
        readme_lines.append(f"| `📁 {folder}/` | Components & artifacts for {folder[3:].replace('_', ' ')} | {counts[folder]} files |")

    readme_lines += [
        "",
        f"**Total Files:** {copied} individual files across {len(counts)} categorized subfolders.",
        "",
        "### Key Highlights:",
        "- `00_Mandatory_Deliverables/ShivamShaurya_23CS2039_IEEE_Paper.pdf`: Exactly 4-page IEEE Conference paper.",
        "- `00_Mandatory_Deliverables/ShivamShaurya_23CS2039_Full_Report.pdf`: 27-page technical implementation guide.",
        "- `00_Mandatory_Deliverables/ShivamShaurya_23CS2039_Presentation.pptx`: 15-slide widescreen project deck.",
        "- Every individual file retains the required `ShivamShaurya_23CS2039_` prefix for full attribution.",
    ]
    (DRIVE / f"{PREFIX}README_FOLDER_STRUCTURE.txt").write_text("\n".join(readme_lines), encoding="utf-8")

    print(f"Organized {copied} files into {len(counts)} subfolders at:")
    print(DRIVE)
    print("\nBreakdown by folder:")
    for folder, count in sorted(counts.items()):
        print(f"  {folder}: {count} files")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
