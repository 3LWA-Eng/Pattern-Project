# Pattern-Project
Wheat disease classification

Run the dashboard on Windows

Extract the ZIP, keep the models folder beside app.py and open PowerShell
in the folder containing app.py. The saved models use Python 3.13.7.
Use Python 3.13 and the pinned package versions in requirements.txt.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

For later sessions, run only the last command. Select SVM, KNN or Naive
Bayes in the dashboard and upload a wheat image. The classifier always
chooses one of five diseases and has no healthy or unknown category.

The dashboard imports preprocessing and feature extraction from
train_models.py. The fitted models, extracted features and labels are in
models/wheat_five_diseases.joblib. The dashboard works without the raw
dataset. Only load model files from a trusted source.

Optional training in train_models.ipynb

Open the project folder in VS Code with the Python and Jupyter extensions.
After the dashboard setup, install the notebook kernel in the same environment.

    .\.venv\Scripts\python.exe -m pip install ipykernel

Obtain the original images separately. Under archive/data, create train,
valid and test folders. Each split needs a folder for each disease.

    Blast
    Brown Rust
    Fusarium Head Blight
    Smut
    Yellow Rust

For example, place the Blast training images in archive/data/train/Blast/.
Select the .venv kernel in train_models.ipynb. Run the first four code
cells to prepare the data. Run the SVM, KNN and Naive Bayes cells in
any order, then run Evaluation and Save Models. The cells run silently.
Save Models replaces the dashboard bundle. Refresh the dashboard to see
the metrics. If you rerun a model, repeat Evaluation and Save Models.

Keep train_models.py beside app.py. The dashboard imports its two functions.
If you change either function in the notebook, update train_models.py too.
To train from PowerShell and save a separate bundle, run

    .\.venv\Scripts\python.exe train_models.py --output models/retrained.joblib

Omitting --output replaces the bundle used by the dashboard.
