🎮 Gaming Behavior & Psychological Analysis (Data Mining Project)
📌 Overview

This project analyzes the relationship between gaming habits and psychological indicators such as anxiety, social phobia, and life satisfaction.

The dataset includes variables like:

Gaming hours
Age
Gender
Psychological scale scores (GAD_T, SPIN_T, SWL_T)
🧠 Methods

The following data mining techniques were applied:

Data Cleaning (handling missing values, removing empty columns)
Outlier Handling (clipping extreme values)
Correlation Analysis
Feature Selection (removing highly correlated variables)
Clustering (K-Means)
⚙️ Technologies
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
📊 Dataset

GamingStudy dataset (psychological + gaming behavior data)

Note: Place the dataset in the same folder as main.py. If the dataset is not included, provide a download link here.

🚀 How to Run
Clone or download the repository and go into the folder:
git clone <repository-link>
cd <repository-folder>
Install required packages:
pip install -r requirements.txt
Make sure the dataset (e.g., gaming_study.csv) is in the same folder as main.py.
Run the project:
python main.py

💡 Notes:

If your dataset is in a different folder, update the path inside main.py:
df = pd.read_csv("path/to/your/dataset.csv")
pip install -r requirements.txt