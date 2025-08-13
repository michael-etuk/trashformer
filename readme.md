# 🗑️ Trashformer - Trash Classification App

Trashformer is a **Streamlit web application** that classifies uploaded images as **Trash** or **Not Trash** using a trained TensorFlow model.  
It also includes a **feedback system** that allows users to mark predictions as correct or incorrect, logging the results for potential retraining.

This project references the **[TrashNet dataset](https://github.com/garythung/trashnet)** for trash images.

---

## 🚀 Features
- **Image Classification** — Predicts if an image contains trash or not.
- **Confidence Score** — Displays the model’s confidence.
- **Feedback Logging** — Buttons for **Correct ✅** or **Incorrect ❌** store results in `feedback.csv`.
- **User-Friendly Interface** — Streamlit interface makes uploading and testing images easy.

---

## 📦 Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/michael-etuk/trashformer.git
cd trashformer
```

### 2️⃣ Create and activate a virtual environment
```bash

python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```
### 3️⃣ Install dependencies
```bash

pip install -r requirements.txt
```
### 4️⃣ Place your trained model

Save your trained TensorFlow model as model.h5 in the project root.

### ▶️ Usage
Run the Streamlit app:
```bash

streamlit run app.py
```
Steps:
Upload an image (jpg, jpeg, or png).
View the predicted label and confidence.
Click Correct ✅ or Incorrect ❌ to log feedback in feedback.csv.

### 📂 Project Structure
```bash

trashformer/
│-- app.py               # Main Streamlit application
│-- model.h5             # Trained TensorFlow model
│-- requirements.txt     # Python dependencies
│-- feedback.csv         # Logged feedback (created automatically)
│-- README.md            # Project documentation
```
### 📊 Feedback System
Feedback is stored in feedback.csv with columns:

```sql

image_filename, predicted_label, result
example.jpg, Trash, correct
example2.png, Not Trash, incorrect
```
This allows for future model retraining to improve accuracy.

### 🛠 Requirements
Python 3.9+
TensorFlow
Streamlit
NumPy
Pillow
Pandas

Install all requirements with:

```bash

pip install -r requirements.txt
```

### 💡 Future Improvements
Save uploaded images for retraining datasets.
Support batch uploads.
Add a dashboard to monitor model performance over time.
Fine-tune the model using feedback data.

### 📜 References
Trash images dataset: TrashNet

