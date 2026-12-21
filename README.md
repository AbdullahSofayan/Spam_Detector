# Spam Detector AI

A Machine Learning application that detects whether a text message is **Spam** or **Ham (Not Spam)**.

The project uses Scikit-learn to train a text classification model, FastAPI to provide a REST API, and Docker to containerize the application.

## Features

- Detects spam and legitimate messages.
- Uses a Machine Learning pipeline with CountVectorizer and Multinomial Naive Bayes.
- Provides a REST API using FastAPI.
- Includes a simple web interface.
- Supports Docker deployment.
- Prepared for AWS Lambda deployment using Mangum.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib
- FastAPI
- Uvicorn
- Docker
- Mangum

## Project Structure

```text
AI-Project/
│
├── api.py
├── train_model.py
├── spam_model.py
├── main.py
├── spam.csv
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── README.md
│
├── models/
│   └── spam_pipeline.joblib
│
└── static/
    └── index.html
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/AbdullahSofayan/Spam_Detector.git
cd Spam_Detector
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

**Windows (Command Prompt):**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Machine Learning Model

Run the training script:

```bash
python train_model.py
```

This process will:

1. Load the dataset from `spam.csv`.
2. Preprocess the message labels.
3. Split the dataset into training and testing sets.
4. Train the Machine Learning pipeline.
5. Evaluate the model accuracy.
6. Save the trained model to `models/spam_pipeline.joblib`.

### 5. Run the Application

Start the FastAPI server:

```bash
uvicorn api:app --reload
```

Open the application in your browser:

http://127.0.0.1:8000

You can also access the interactive API documentation at:

http://127.0.0.1:8000/docs

## Running with Docker

Make sure Docker Desktop is running.

### 1. Build the Docker Image

```bash
docker build -t spam-detector-api .
```

### 2. Run the Container

```bash
docker run -d -p 8000:8000 --name spam-detector spam-detector-api
```

### 3. Access the Application

Open:

http://localhost:8000

### 4. Stop the Container

```bash
docker stop spam-detector
```

To remove the container:

```bash
docker rm spam-detector
```

## API Usage

### Endpoint

`POST /predict`

### Request Body

```json
{
    "message": "Congratulations! You have won a free prize."
}
```

### Response Example

```json
{
    "message": "Congratulations! You have won a free prize.",
    "prediction": "Spam"
}
```

The API returns one of two classifications:

- **Spam:** The message is classified as unwanted or spam.
- **Ham:** The message is classified as legitimate.

## Machine Learning Approach

The project uses a Scikit-learn Pipeline consisting of:

1. **CountVectorizer:** Converts text messages into numerical feature vectors.
2. **Multinomial Naive Bayes:** Classifies messages based on their extracted features.

The trained pipeline is saved using Joblib and loaded by the API for predictions.

## Future Improvements

- Deploy the application using AWS Lambda.
- Add automated model evaluation.
- Implement model versioning.
- Improve the web interface.
- Add monitoring and logging.

## Author

Abdullah Alsofayan

GitHub: [AbdullahSofayan](https://github.com/AbdullahSofayan)
