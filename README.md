# LEGO Brick Recognition

## Project Summary

This project develops a data-science prototype that identifies individual LEGO bricks in an image of a pile, classifies them by official LEGO part number, and finds LEGO sets that can be built from the detected inventory. The project follows the complete workflow from understanding the problem and preparing data to training, evaluating, and demonstrating a working solution.

The current implementation direction is a YOLO-based object-detection model, trained first on the available public dataset and later adapted to real-world images. Detected part numbers and estimated quantities are matched against downloaded Rebrickable set inventories.

## Problem Statement

Given an image containing a pile of LEGO bricks, the tool should:

1. Detect individual bricks, including bricks that may be close together or partially overlapping.
2. Classify each detected brick by its official LEGO part number.
3. Aggregate detections into a part inventory with estimated quantities.
4. Query LEGO set data using the inventory.
5. Return sets that can be built with the detected pieces.
6. Demonstrate the complete pipeline in a working prototype.

The intended input is a phone photograph of a bag or collection of LEGO bricks. The central product idea is an AI-powered system that recommends buildable LEGO sets from one image.

## Project Goals

- Become familiar with the problem and the available data.
- Break the overall problem into manageable sub-problems.
- Prepare and analyze the image data.
- Develop and evaluate a YOLO object-detection model.
- Adapt the model to the domain gap between rendered training data and real photographs.
- Evaluate all relevant approaches using documented metrics.
- Connect detected part numbers and quantities to Rebrickable set inventory data.
- Combine the recognition and set-matching components into a working prototype.
- Present the current status, technical choices, quality, and functionality.

## Planned Sub-problems

- **Data understanding:** Explore image formats, labels, LEGO categories, and the difference between photographs and rendered images.
- **Data preparation:** Organize the dataset, create training/validation/test splits, and apply suitable preprocessing or augmentation.
- **Recognition:** Detect individual bricks and classify them by part number with YOLO.
- **Evaluation:** Define metrics and test whether results generalize from rendered images to real photographs.
- **Subsequent process:** Aggregate detected part IDs and quantities, then find buildable sets through Rebrickable.
- **Prototype:** Connect image input, recognition, result presentation, and the subsequent process into one demonstrable application.

## Dataset

The initial dataset reference is:

<https://mostwiedzy.pl/en/open-research-data/lego-bricks-for-training-classification-network,202309140842198941751-0>

Current notes:

- Approximate size: **6 GB**
- Approximate composition: **10% photographs and 90% rendered images**
- Reported classes: **447**, organized by official LEGO part number
- Images are pre-sorted in folders by part number
- Main expected use: pre-training and evaluating LEGO-brick recognition methods

The main risk is a domain gap: the dataset uses mostly rendered images and white backgrounds, while the prototype must handle phone photographs, real backgrounds, lighting changes, and imperfect viewpoints. The dataset license, exact label structure, class balance, and image quality still need to be verified during the data-understanding phase.

### Supplemental image collection

The repository also contains a locally collected image set in [`Legosteine_comp/`](Legosteine_comp/). Each subfolder is named with the official LEGO part number of the brick shown in its images, so the folder name is the class label:

- **19 part-number classes**
- **104 JPEG images**
- **4–11 JPEG images per class**
- Part numbers: `2654`, `3002`, `3003`, `3004`, `3005`, `3009`, `3010`, `3020`, `3021`, `3022`, `3023`, `3062`, `3622`, `3623`, `3666`, `3710`, `4073`, `54200`, and `6215`

This collection is intended for the real-image/domain-adaptation stage and is separate from the public 447-class dataset. The folder names provide image-level class labels; object-detection bounding-box annotations and an explicit train/validation/test split still need to be created. The current collection does not yet provide five images for every target class, so additional captures or a revised fine-tuning scope may be required.

## Methods to Investigate

The project must not use a pre-existing end-to-end tool that directly solves LEGO-brick recognition. Instead, the team will develop and evaluate its own approach using data-science techniques.

The current method is:

- **YOLO object detection:** A one-stage detector suited to fast inference and a lightweight live demo.
- **Transfer learning:** Start from a pretrained model and train it on the LEGO dataset.
- **Data augmentation:** Use transformations such as rotation, flipping, brightness changes, and mosaic augmentation.
- **Real-image fine-tuning:** Use the supplemental collection in `Legosteine_comp/` as the starting point, add bounding-box labels and a leakage-safe split, then augment and fine-tune the pretrained detector.

Faster R-CNN is the first comparison prototype for small or overlapping objects. A YOLO prototype will be added afterward and measured with the same image and hardware settings. Random Forest may be used as a classical classification baseline, but it cannot directly solve the multi-object detection problem. The final choice must still be supported by evaluation results.

## Evaluation

Evaluation should measure both recognition quality and practical usability. Depending on the final task definition, relevant metrics may include:

- Accuracy
- Precision, recall, and F1-score
- Per-class performance and confusion matrix
- Top-k accuracy for visually similar bricks
- Detection metrics such as IoU or mAP, if object detection is used
- Inference time and resource requirements
- Performance on real photographs compared with rendered images
- Set-recommendation quality, including whether returned sets satisfy required part quantities

All experiments should document the dataset split, preprocessing, model or algorithm, parameters, metrics, and results. Test data must remain separate from training decisions.

## Prototype and Live Demonstration

The prototype should allow a user to provide an image and receive interpretable output. The live demonstration should show:

1. Image input.
2. Recognition results.
3. Detected part numbers, quantities, and confidence values.
4. A structured inventory matched against local Rebrickable set data.
5. LEGO sets that can be built with the detected pieces.

The planned interface is a lightweight web application, for example Streamlit.

**Current implementation:** [`projectV1/UI/`](projectV1/UI/README.md) is a modular
Streamlit app. It chooses the desktop or mobile layout automatically from the
user agent, takes a photo (upload or camera), runs detection → box cropping →
classification, and lists the detected part numbers with quantities and
confidence. Models are picked from [`MODELS/`](MODELS/README.md); no path is
hard-coded.

After analysis, the shared UI result flow uses
`projectV1/UI/webapp/core/recommender.py` to find up to 10 complete sets in the
local Rebrickable downloads. Candidate sets come from
`helper/set_recommender/rebrickable_all_downloads/seperate set csvs/`; exact
buckets cover 1–60 parts and range buckets cover 60–500. The UI size slider
defaults to 1–500 and lets users limit suggested set sizes. Set inventories
are joined through `inventories.csv` and `inventory_parts.csv`.
Matching groups by part number, ignores color and spare parts, and excludes
minifigs. A local SQLite index is created automatically on first use and
rebuilt when the source inventory CSVs change. Candidate buckets are searched
largest first without exceeding the detected piece count. The recommendation
limit is configurable with
`MAX_RECOMMENDATIONS` in `webapp/core/recommender.py`. No API key or network
request is needed.

The standalone helper accepts a JSON inventory file:

```powershell
python helper/set_recommender/set_recommender inventory.json
```

For example, `inventory.json` can contain `{"3001": 2, "3003": 1}`.

```bash
./projectV1/UI/run_app.sh              # HTTP, reachable in the local network
./projectV1/UI/run_app.sh --https      # HTTPS for the iPhone live camera (mkcert)
```

Or directly:

```bash
streamlit run projectV1/UI/app.py
```

The camera API requires HTTPS (or localhost); over plain HTTP the "take
photo" option falls back to the iPhone file dialog with "Take Photo".

## Technology and Documentation

Source code will be written in Python and documented clearly. The project documentation should explain:

- How to install dependencies and run the project.
- How the data is organized and prepared.
- Which tools, libraries, and technologies are used.
- How models or algorithms are trained and applied.
- How evaluation is performed and interpreted.
- The current limitations and next development steps.

The currently selected technologies are:

- **Python:** Main programming language.
- **YOLO:** Object-detection model and training framework.
- **Faster R-CNN:** Initial two-stage object-detection prototype for comparison with YOLO.
- **Git:** Source-code versioning and collaboration.
- **Rebrickable downloads:** Local set and inventory CSVs for quantity-aware matching.
- **Streamlit:** Lightweight live-demo interface (`projectV1/UI/`).

The exact Python packages, model variant, and local data files will be recorded as implementation decisions are made.

## Faster R-CNN prototype

The first executable prototype is [`faster_rcnn_prototype.py`](faster_rcnn_prototype.py). It trains a small Faster R-CNN model on the supplemental `Legosteine_comp/` images, using the numeric folder name as the part-number class, then runs one timed inference and writes an annotated image.

Create or use the repository virtual environment, then activate it before installing dependencies or running the prototype. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow scripts for the current user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

On Windows Command Prompt, activate it with:

```bat
.venv\Scripts\activate.bat
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the prototype from the repository root:

```powershell
python faster_rcnn_prototype.py
```

The default run uses two epochs and a pretrained ResNet-50 FPN backbone. The first run may download the torchvision weights. For a faster CPU smoke test, use:

```powershell
python faster_rcnn_prototype.py --no-pretrained --epochs 1 --max-images 20 --device cpu
```

The script prints training and validation loss, inference time in milliseconds per image, the number of detections above the confidence threshold, and the path to `faster_rcnn_result.jpg`. Record the reported inference time under the same hardware and image settings when the YOLO prototype is added.

For a timing-only check that does not wait for training, run:

```powershell
python faster_rcnn_prototype.py --benchmark-only --no-pretrained --device cpu
```

This measures an initialized model rather than a trained model. For a trained timing comparison, run the normal command and wait for the per-batch progress messages before the final inference result.

**Important limitation:** the current folders provide image-level class labels, not bounding boxes. Until proper annotations are created, the prototype treats the entire image as one brick and one bounding box. Its result demonstrates the training and timing workflow, but it is not yet a valid pile-of-bricks detector.

## YOLO prototype

The comparison prototype is [`yolo_prototype.py`](yolo_prototype.py). It uses the same 19 classes, deterministic per-class split, full-image box assumption, two training epochs, and timed single-image inference as the Faster R-CNN prototype. It creates the temporary YOLO-format dataset in `.yolo_dataset/`.

After activating `.venv` and installing the updated requirements, run:

```powershell
python yolo_prototype.py
```

For a quick CPU smoke test:

```powershell
python yolo_prototype.py --no-pretrained --epochs 1 --max-images 20 --device cpu
```

The default run downloads the small `yolov8n` pretrained weights. It prints inference time in milliseconds per image and saves `yolo_result.jpg`. Compare this value with Faster R-CNN only when using the same device, image, warm-up approach, and confidence threshold. The timing is an inference comparison, not a complete accuracy comparison.

## Presentation Requirements

The presentation should take **10–15 minutes** and cover:

- The current status of the project.
- The problem and its sub-problems.
- The tools and technologies used.
- The chosen approach and the reasoning behind it.
- Evaluation results and solution quality.
- A live demonstration of the prototype and its functionality.
- Current limitations and planned next steps.

## Schedule

The timetable provided for the project is:

| Date | Activity |
|---|---|
| 08.10. | Introduction |
| 15.10. | No teaching |
| 22.10. | Presentation |
| Autumn break | Break |
| 05.11. | No teaching |
| 12.11. | Working session |
| 19.11. | Presentation |
| Block week | Block week |
| 03.12. | No teaching |
| 10.12. | Working session |
| 17.12. | Presentation |
| Christmas | Break |
| 07.01. | Working session |
| 14.01. | No teaching |
| 21.01. | Evaluation |
| 28.01. | Final presentation |
| 07.02. 23:59:59 | Self-reflection deadline |

The year for these dates should be confirmed with the course schedule.

## Current Status

- [x] Problem defined and end-to-end pipeline designed
- [x] Initial task requirements documented
- [x] Dataset selected and reference recorded
- [x] YOLO selected as the initial detection framework
- [x] Rebrickable set data selected for the subsequent process
- [x] Git repository and development environment setup started
- [x] Supplemental image collection added with part-number folder labels
- [x] Executable Faster R-CNN prototype added
- [ ] Public dataset downloaded and inspected in the repository workflow
- [ ] Supplemental images annotated and split for training, validation, and testing
- [ ] First YOLO transfer-learning run completed
- [ ] Evaluation protocol and results documented
- [x] Rebrickable inventory and set-matching integration implemented
- [x] Lightweight live-demo interface implemented (`projectV1/UI/`)
- [ ] Working prototype integrated
- [ ] Presentation prepared
- [ ] Final documentation and self-reflection completed

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the detailed work plan and milestones.

## Project Constraints

- Do not use a pre-existing tool that directly solves the complete LEGO-brick recognition problem.
- Use data-science and AI knowledge to develop and extend the solution.
- Compare and test methods instead of relying on an unverified assumption.
- Keep the Python source code documented.
- Report the current project status honestly, including limitations and failed experiments.
