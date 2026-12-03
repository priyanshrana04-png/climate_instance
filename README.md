[README.md](https://github.com/user-attachments/files/35807778/README.md)
# Climate Stance Detection for Hindi and Bengali

An AI-based NLP application that classifies Hindi and Bengali comments
about climate change and global warming into three stance categories
using **MuRIL fine-tuned with LoRA**.

The project provides a Streamlit web interface for individual and batch
predictions, along with a command-line inference script for CSV
evaluation files.

## 🚀 Live Application

**Try the application here:**

[Climate Stance Detection -- Live
Demo](https://climateinstance.streamlit.app/)

The application supports:

-   Individual comment classification.
-   Batch prediction through CSV uploads.
-   Prediction confidence scores.
-   Class probability visualization.
-   Downloadable prediction results.

## 1. Project Overview

**Target claim:**

> "Climate change and global warming is a serious concern."

The model classifies comments into three categories:

  Label     Meaning
  --------- -------------------------------------------------
  Favour    Supports or agrees with the target claim
  Against   Opposes or disagrees with the target claim
  None      No clear stance, neutral, or irrelevant comment

**Supported languages:** Hindi and Bengali.

## 2. Model and Technology

  Component                         Technology
  --------------------------------- ------------------------------------------
  Base language model               Google MuRIL (`google/muril-base-cased`)
  Fine-tuning                       LoRA (Low-Rank Adaptation)
  Deep learning framework           PyTorch
  NLP framework                     Hugging Face Transformers
  Parameter-efficient fine-tuning   PEFT
  Web application                   Streamlit
  Data processing                   Pandas
  Model serialization               Safetensors
  Hardware used for training        NVIDIA GPU

### LoRA configuration

-   Rank: 8
-   Alpha: 16
-   Dropout: 0.05
-   Target modules: query, key, value, dense
-   Maximum sequence length: 128
-   Training epochs: 5
-   Learning rate: 0.0002

## 3. Model Architecture

The system uses Google's multilingual MuRIL model, fine-tuned using
Low-Rank Adaptation (LoRA) for three-class stance classification.

``` text
             Input Comment
           (Hindi / Bengali)
                    |
                    v
          Text Tokenization
                    |
                    v
          MuRIL Base Model
       (google/muril-base-cased)
                    |
                    v
          LoRA Fine-tuning
       (Query, Key, Value, Dense)
                    |
                    v
       Classification Head
                    |
                    v
          Softmax Probabilities
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Against   Favour     None
```

### Architecture components

1.  **Input:** A Hindi or Bengali text comment.
2.  **Tokenization:** Converts the input text into tokens and numerical
    representations using the MuRIL tokenizer.
3.  **Base model:** MuRIL extracts contextual multilingual
    representations from the input.
4.  **LoRA adapters:** Learn task-specific representations by updating a
    small number of additional parameters rather than fine-tuning the
    entire base model.
5.  **Classification head:** Produces scores for the three stance
    categories.
6.  **Prediction:** Softmax converts the scores into probabilities, and
    the highest-probability class becomes the predicted label.

### Model parameters

  Parameter                     Value
  ----------------------------- -----------------------------
  Base model                    `google/muril-base-cased`
  Fine-tuning method            LoRA
  LoRA rank                     8
  LoRA alpha                    16
  LoRA dropout                  0.05
  Trainable parameters          Approximately 1.34 million
  Total base model parameters   Approximately 238.9 million
  Maximum sequence length       128
  Number of output classes      3

## 4. Model Directory Structure

The fine-tuned model is stored in:

`models/muril_lora_v2/final/`

``` text
final/
│
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── README.md
```

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `adapter_config.json`               Stores LoRA configuration and base
                                      model reference

  `adapter_model.safetensors`         Stores trained LoRA adapter and
                                      saved classification parameters

  `tokenizer.json`                    Tokenizer vocabulary and processing
                                      configuration

  `tokenizer_config.json`             Tokenizer settings

  `README.md`                         Model information and metadata
  -----------------------------------------------------------------------

**Important:** The repository stores the fine-tuned adapter, not a
complete copy of the MuRIL base model. The base model is loaded from
Hugging Face when the application starts.

## 5. Evaluation Results

The current V2 model achieved the following results on the project's
stratified test split:

  Metric               Score
  ----------------- --------
  Accuracy            97.63%
  Macro Precision     97.70%
  Macro Recall        97.64%
  Macro F1-score      97.67%

### Per-language Macro F1

  Language     Macro F1
  ---------- ----------
  Hindi         96.996%
  Bengali       98.224%

### Confusion Matrix

Rows represent actual labels and columns represent predicted labels.

  Actual / Predicted     Against   Favour   None
  -------------------- --------- -------- ------
  Against                     67        1      0
  Favour                       1       73      1
  None                         0        2     66

**Evaluation note:** These scores are from the current stratified test
split. They should not be interpreted as guaranteed performance on
unseen real-world YouTube comments.

## 6. Inference Workflow

The application follows this workflow:

1.  The user enters an individual comment or uploads a CSV file.
2.  The input text is passed to the MuRIL tokenizer.
3.  Tokenized input is passed through the MuRIL base model with the
    trained LoRA adapter.
4.  The classification head generates three class scores.
5.  Softmax calculates class probabilities.
6.  The class with the highest probability is returned as the predicted
    stance.
7.  The application displays the prediction and confidence score.

### CSV Input Format

``` csv
Id,text
1,जलवायु परिवर्तन एक गंभीर समस्या है।
2,গ্লোবাল ওয়ার্মিং নিয়ে অযথা ভয় ছড়ানো হচ্ছে।
```

### CSV Output Format

``` csv
Id,label
1,Favour
2,Against
```

## 7. Features

-   Individual Hindi and Bengali comment classification.
-   Batch CSV prediction.
-   Confidence score and class probability visualization.
-   Downloadable prediction results.
-   GPU inference when CUDA is available.
-   CPU inference support.
-   Command-line prediction script for assignment evaluation files.

## 8. Installation and Local Setup

### Clone the repository

``` bash
git clone https://github.com/priyanshrana04-png/climate_instance.git
cd climate_instance
```

### Create a virtual environment

``` bash
python -m venv venv
source venv/bin/activate
```

### Install dependencies

``` bash
python -m pip install -r requirements.txt
```

For GPU-enabled local inference, install a PyTorch build compatible with
your CUDA environment.

### Run the application

``` bash
streamlit run app.py
```

The application will be available at:

[http://localhost:8501](http://localhost:8501/)

## 9. Project Structure

``` text
climate_instance/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── scripts/
│   ├── predict.py
│   ├── train_muril_lora_v2.py
│   ├── evaluate_muril.py
│   └── prepare_muril_dataset.py
│
├── models/
│   └── muril_lora_v2/
│       └── final/
│           ├── adapter_config.json
│           ├── adapter_model.safetensors
│           ├── tokenizer.json
│           └── tokenizer_config.json
│
└── reports/
    └── muril_lora_v2/
        ├── test_metrics.json
        ├── classification_report.txt
        ├── confusion_matrix.csv
        └── language_metrics.json
```

## 10. Limitations

-   The model is designed for Hindi and Bengali comments.
-   The classification task is limited to the three defined stance
    categories.
-   The model's evaluation results are based on the project's existing
    test split.
-   Performance on unseen comments, dialects, code-mixed text, and
    informal spellings may vary.
-   The MuRIL base model must be accessible when loading the adapter for
    inference.

## 11. Acknowledgements

-   [Google Research --
    MuRIL](https://huggingface.co/google/muril-base-cased)
-   [Hugging Face
    Transformers](https://huggingface.co/docs/transformers/index)
-   [Hugging Face PEFT](https://huggingface.co/docs/peft/index)
-   [Streamlit](https://streamlit.io/)

------------------------------------------------------------------------

**Project:** Climate Stance Detection for Hindi and Bengali\
**Model:** MuRIL + LoRA\
**Application:** [Live Demo](https://climateinstance.streamlit.app/)\
**Repository:**
[GitHub](https://github.com/priyanshrana04-png/climate_instance)
