\# Stroke Classifier — Backend



Python backend for \*\*"Binary Classification of Ischemic Stroke Lesions from

Diffusion-Weighted MRI Using Attention-Gated 2D CNN with Grad-CAM

Visualization"\*\* (Amado, Cordova, Espiña, Maglalang — UST, 2026).



The FastAPI service exposes the trained models and thesis artifacts to the

React frontend.


## Run the API locally


From this directory, after installing the project dependencies:


```powershell

.venv\Scripts\Activate.ps1

pip install -e .

python -m uvicorn stroke_classifier.api.main:app --reload --port 8000

```


Verify the service before opening the frontend:


```powershell

Invoke-RestMethod http://localhost:8000/api/health

```


The frontend's Vite development server proxies `/api` requests to this
service, so run it separately from `frontend`:


```powershell

npm install

npm run dev

```



\## Tech stack (pinned to the manuscript, Ch. III.D / p.61)



| Component     | Version                              |

|----------------|---------------------------------------|

| Python         | 3.13                                   |

| PyTorch        | 2.11.0 (CUDA build on GPU machines)   |

| torchvision    | 0.26.0                                 |

| NumPy          | 2.4.6 ("NumPy 2.x")                    |

| OpenCV         | 4.11.0.86                              |

| scikit-learn   | 1.8.0                                  |

| nibabel        | 5.4.2 (NIfTI I/O)                      |



\## Setup (do this once per machine)



\### 1. Python 3.13



Check you have it: `py -3.13 --version` (Windows) or `python3.13 --version`

(Mac/Linux). If missing, install it from python.org or via your package

manager.



\### 2. Virtual environment



```powershell

cd backend

py -3.13 -m venv .venv

.venv\\Scripts\\Activate.ps1

```



If PowerShell blocks the activate command with an execution-policy error:



```powershell

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

```



(You may also see a harmless `Could not find platform independent

libraries <prefix>` warning on some machines — safe to ignore.)



\### 3. Base dependencies



```powershell

python -m pip install --upgrade pip

pip install -r requirements.txt

```



\### 4. PyTorch (separate step — depends on your machine)



\*\*If you have an NVIDIA GPU:\*\*



```powershell

nvidia-smi

```



Check the `CUDA Version` reported top-right (this is the max your driver

supports). Then:



```powershell

pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

```



If that 404s or `torch.cuda.is\_available()` still comes back `False`, try

`cu126` instead of `cu128` in the URL above.



\*\*If you don't have an NVIDIA GPU\*\* (or just want CPU for now):



```powershell

pip install torch==2.11.0 torchvision==0.26.0

```



Verify either way:



```powershell

python -c "import torch; print(torch.\_\_version\_\_, '| cuda available:', torch.cuda.is\_available())"

```



\### 5. Dataset



Not included in git (too large). Download the ISLES-2022 Multi-Modal MRI

Stroke Dataset yourself and place it at `data/raw/ISLES-2022/` in this

layout:data/raw/ISLES-2022/

dataset\_description.json, LICENSE, participants.tsv, README

sub-strokecase0001/ses-0001/

dwi/sub-strokecase0001\_ses-0001\_dwi.nii.gz

dwi/sub-strokecase0001\_ses-0001\_adc.nii.gz (unused by this study)

anat/sub-strokecase0001\_ses-0001\_FLAIR.nii.gz (unused by this study)

... (sub-strokecase0002 .. sub-strokecase0250)

derivatives/sub-strokecase0001/ses-0001/

sub-strokecase0001\_ses-0001\_msk.nii.gz (expert lesion mask)



Only DWI is used as model input (manuscript p.21, p.53); ADC/FLAIR are

present on disk but unused.



\### 6. Verify everything's wired up



```powershell

python scripts/check\_setup.py

```



This should print all dependency versions, confirm 250 subjects are

discovered, and run a live preprocessing pass on one real subject.



\## Status



Environment set up and verified on both a CPU-only cloud sandbox and a

real RTX 4060 Windows machine. Dataset staged. Model architecture,

training loop, evaluation, and Grad-CAM are \*\*not implemented yet\*\*.



