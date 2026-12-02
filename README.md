# Plastic Sorting and Upcycling System (laptop + ESP32, 4 bins: PET, HDPE, PP, LDPE)

## Folder structure
dataset/ (PET HDPE PP LDPE PS)   training images, one folder per class
test_images/ (PET HDPE PP LDPE)  photos NOT used in training
downloads/                       unzipped Roboflow datasets
models/  data/  results/  docs/
src/                             all Python files
esp32/esp32_sorter/              Arduino sketch

## IDE
VS Code for Python (install the Python extension, File > Open Folder). Arduino IDE 2 for the .ino file.
Use Python 3.10 or 3.11.

## Setup (VS Code terminal, project root)
python -m venv venv
venv\Scripts\activate        (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

## Run order
1. Fill dataset/:
   Download each Roboflow dataset by hand (YOLOv8 zip), unzip into downloads/<name>, then import:
   python src/import_roboflow.py --src downloads/wadaba --map "PET=PET,HDPE=HDPE,LDPE=LDPE,PP=PP" --prefix wadaba
   python src/import_roboflow.py --src downloads/ecosift_hdpe --map "2=HDPE" --prefix ecohdpe
   python src/import_roboflow.py --src downloads/ecosift_pet --map "Trash plastic=PET" --prefix ecopet
   python src/import_roboflow.py --src downloads/bottle_mmt --map "PET Bottle=PET" --prefix mmt
   python src/import_roboflow.py --src downloads/plastic_wrapper --map "LDPE=LDPE" --prefix wrap
   (check the class names in each data.yaml and fix the part before the = if needed)
   python src/capture_images.py          (your own photos: p=PET h=HDPE o=PP l=LDPE s=PS)
2. python src/train_model.py
3. python src/live_detect.py             (hold an item up, see its type; q = quit)
4. python src/strength_model.py          (rename data/strength_data_template.csv to strength_data.csv
                                          after adding 10+ real rows, otherwise demo data is used)
5. Terminal 1: uvicorn backend:app --app-dir src --port 8000
6. Terminal 2: streamlit run src/dashboard.py
7. Flash esp32_sorter.ino from Arduino IDE, then close the Serial Monitor.
8. Terminal 3: python src/laptop_sorter.py --port COM3    (SPACE = sort an item, q = quit)

## Demo without hardware
Start steps 5 and 6, then: python src/demo_seed.py

## For the report
python src/evaluate.py --dir test_images
