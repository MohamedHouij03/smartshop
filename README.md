# SmartShop

SmartShop predicts whether an online shopper will make a purchase based on their browsing session.

It is a university MLOps project built with Python, scikit-learn, MLflow, FastAPI and Docker.

## Project Overview

The objective of SmartShop is to predict whether a website visitor will make a purchase (`Revenue`) using browsing session data.

The project includes:
- Data preparation and preprocessing.
- Machine learning model training and evaluation.
- Experiment tracking and model registration with MLflow.
- A REST API developed with FastAPI.
- Docker containerization of the API and the champion model.
- Automated testing with pytest.

## MLOps Architecture

We export the champion model and commit it alongside the FastAPI code. A push to `develop` triggers two independent pipelines that test and package that saved model.

```mermaid
flowchart TD
    subgraph Training["Training and model selection"]
        Data["Online shopping sessions"] --> Split["Prepare data and split into training and test sets"]
        Split --> Train["Train Logistic Regression and Random Forest"]
        Train --> Runs["Log parameters, metrics and models in MLflow"]
        Runs -->|Highest mean F1 across five folds| Registry["MLflow Model Registry · champion"]
    end

    Registry -->|Export| Model["models/champion/model.pkl"]
    Model --> Repo["GitHub repository"]
    API["FastAPI code"] --> Repo

    subgraph Delivery["Continuous integration and delivery"]
        Repo --> Push["Push to develop"]
        Push --> Actions["GitHub Actions"]
        Push -->|GitHub webhook| Jenkins["Jenkins"]
        Actions --> Tests["Run pytest in each pipeline"]
        Jenkins --> Tests
        Tests --> Build["Build Docker image with FastAPI and the champion model"]
        Build --> Check["Start a container and check /health"]
        Check -->|Passed| GHCR["Publish image to GitHub Container Registry"]
    end

    GHCR -->|docker pull and docker run| Service["SmartShop API · /health and /predict"]
```

## Installation

You need Python 3.11 or newer. The commands below are for Windows PowerShell.

```powershell
git clone https://github.com/MohamedHouij03/smartshop.git
cd smartshop

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Run all commands from the project root directory.

## Data Preparation

The project uses the Online Shoppers Purchasing Intention dataset.

Run the following command to prepare the data:

```powershell
python data_preparation.py
```

This script cleans the dataset and generates:
- `data/train.csv`
- `data/test.csv`

These datasets are used for model training and final evaluation.

## Model Training and MLflow

The MLflow tracking files (`mlflow.db` and `mlruns/`) are not included in the repository. Each person creates their own local MLflow experiments and model registry.

Run:

```powershell
python training/train_mlflow.py
python training/register_champion.py
```

1. `train_mlflow.py` trains Logistic Regression and Random Forest models and logs their results and artifacts in MLflow.
2. `register_champion.py` registers the best-performing model in the MLflow Model Registry under the name `smartshop-purchase-prediction` with the `champion` alias.

Run both scripts again after any change to the training code.

The saved model is a scikit-learn Pipeline containing preprocessing, encoding, scaling and classification steps. It accepts raw session data directly.

### Model Selection

The dataset is imbalanced, with fewer purchasing sessions than non-purchasing sessions.
We chose F1-score because it balances precision and recall for buyers, while accuracy alone can be high even when a model misses most buyers.

The champion model is selected using 5-fold cross-validation F1-score on the training set. The test set is used only for final evaluation.

### Results

| Model | Cross-validation F1 | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.616 | 0.623 | 0.911 |
| **Random Forest (Champion)** | **0.682** | **0.685** | **0.930** |

### MLflow Interface

To visualize experiments and compare model runs, start the MLflow UI:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open:

http://127.0.0.1:5000

## Model Export

The FastAPI application uses a local copy of the champion model rather than loading it directly from the MLflow Model Registry.

The exported model is stored in:

```text
models/champion/
├── MLmodel
├── model.pkl
├── conda.yaml
├── python_env.yaml
└── requirements.txt
```

The `model.pkl` file contains the trained scikit-learn Pipeline.

The model artifacts must be available in `models/champion/` before starting the API or building the Docker image.

If a new champion model is registered, export its artifacts to this directory to update the model used by the API.

## API

The project provides a REST API developed with FastAPI.

### Start the API locally

```powershell
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

The API loads the model from:

```text
models/champion/model.pkl
```

### Available Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks whether the API is running |
| `/predict` | POST | Predicts whether a visitor will make a purchase |

### Swagger Documentation

Open:

http://127.0.0.1:8000/docs

The easiest way to test the API is to:
1. Open `POST /predict`.
2. Click **Try it out**.
3. Enter the session data.
4. Click **Execute**.

### Example Request

```json
{
  "Administrative": 3,
  "Administrative_Duration": 87.8,
  "Informational": 0,
  "Informational_Duration": 0.0,
  "ProductRelated": 27,
  "ProductRelated_Duration": 798.3,
  "BounceRates": 0.0,
  "ExitRates": 0.0127,
  "PageValues": 22.9,
  "SpecialDay": 0.0,
  "Month": "Nov",
  "OperatingSystems": 2,
  "Browser": 2,
  "Region": 1,
  "TrafficType": 2,
  "VisitorType": "Returning_Visitor",
  "Weekend": false
}
```

### Example Response

```json
{
  "prediction": 1,
  "purchase_probability": 0.94,
  "message": "Customer is likely to purchase"
}
```

- `prediction = 1`: the visitor is likely to make a purchase.
- `prediction = 0`: the visitor is unlikely to make a purchase.
- `purchase_probability`: estimated probability of purchase.

Invalid input data returns a `422 Unprocessable Entity` response with details about the validation error.

**Note:** `Month` must be one of the following values: `Feb`, `Mar`, `May`, `June`, `Jul`, `Aug`, `Sep`, `Oct`, `Nov` or `Dec`. The original dataset contains no records for January and April.

## Docker

The SmartShop API is containerized using Docker.

The Docker image includes:
- The FastAPI application.
- Python dependencies.
- The exported champion model.

Docker allows the API to run in an isolated and reproducible environment without requiring a local Python environment.

### Build the Docker Image

Run this command from the project root directory:

```powershell
docker build -t smartshop-api:1.0 .
```

### Run the Docker Container

```powershell
docker run -d `
    --name smartshop-container `
    -p 8000:8000 `
    smartshop-api:1.0
```

### Verify the Container

Check that the container is running:

```powershell
docker ps
```

View the container logs:

```powershell
docker logs smartshop-container
```

### Test the API in Docker

Health check:

http://localhost:8000/health

Swagger documentation:

http://localhost:8000/docs

The API is available on port `8000`.

The `/predict` endpoint can be tested directly through Swagger, using the example request provided in the API section.

### Stop and Remove the Container

```powershell
docker stop smartshop-container
docker rm smartshop-container
```

### Important Note

The `models/champion/` directory must be present before building the Docker image because the Dockerfile copies the exported model into the image.

The Docker image uses the model available at build time. If the champion model changes, rebuild the image to include the updated model.

## Tests

Run the test suite with:

```powershell
pytest
```

The tests cover:
- API health check.
- Valid prediction requests.
- Input validation.
- Prediction response format.
- Real model prediction when a locally registered MLflow champion is available.
- Quality and prediction of the exported champion model (`tests/test_champion.py`).

The real model test is skipped if the required MLflow model is not registered on the local machine.

## CI/CD — GitHub Actions and GHCR

**CI (Continuous Integration)** means that every change is tested automatically. **CD** here means Continuous Delivery: when the checks pass, a Docker image that is ready to use is published automatically.

The pipeline is defined in `.github/workflows/ci.yml`:

```text
Push to GitHub → Install dependencies → Run pytest → Build Docker image → Publish to GHCR
```

### When It Runs

GitHub Actions starts the pipeline automatically:

| Event | Tests | Docker build | Publish to GHCR |
|---|---|---|---|
| Push to `feature/**` | Yes | Yes | No |
| Pull request to `develop` | Yes | Yes | No |
| Push to `develop` (including a merged pull request) | Yes | Yes | Yes |

### Job 1: `test`

This job installs the exact packages from `requirements.lock.txt` on Python 3.11 and runs `python -m pytest -v`. The tests check the API, the input validation and the exported champion model. If a test fails, the pipeline stops and nothing is built or published.

### Job 2: `docker`

This job only starts if all the tests pass:

1. It builds the image with the project's `Dockerfile`.
2. It starts the container and calls `/health`. The API loads the model when it starts, so this check fails if the model is missing from the image.
3. After a push to `develop`, it publishes the image to GHCR.

Only `develop` publishes, because it contains the code that the team has already reviewed and merged. Unfinished work on a feature branch can never replace the `latest` image.

### GitHub Container Registry (GHCR)

GHCR is GitHub's storage service for Docker images. Each published image has two tags:
- `latest`: the most recent version of `develop`.
- The commit hash: shows exactly which code is in the image, and makes it possible to go back to an older version.

Download and run the published image:

```powershell
docker pull ghcr.io/mohamedhouij03/smartshop:latest
docker run --rm -p 8000:8000 ghcr.io/mohamedhouij03/smartshop:latest
```

Then open http://localhost:8000/docs.

### See the Results on GitHub

- **Pipeline runs:** the **Actions** tab of the repository. Click a run, then a job, to read its logs.
- **Published image:** the **Packages** section on the main page of the repository.

### GitHub Settings

No password or secret has to be created: the pipeline uses the temporary `GITHUB_TOKEN` that GitHub creates for each run. If something is blocked, check these settings:

- **The pipeline does not start:** in **Settings → Actions → General**, actions must be allowed, including those from `docker/*`.
- **Publishing is refused (403 error):** if the `smartshop` package was already created by hand, open its **Package settings → Manage Actions access** and add this repository with the **Write** role.
- **`docker pull` is refused:** the package is private. Change it in **Package settings → Change visibility**.

## Jenkins CI/CD Pipeline

Jenkins is an automation server that we run ourselves. After each push, it tests SmartShop, builds the Docker image, checks it and publishes it to GHCR.

```text
GitHub push → Webhook → Jenkins → pytest → Docker build → Container check → GHCR
```

### Jenkins and GitHub Actions

Both run the same steps on the same code. The difference is where they run:

| | GitHub Actions | Jenkins |
|---|---|---|
| Runs on | GitHub's servers | Our own computer |
| Defined in | `.github/workflows/ci.yml` | `Jenkinsfile` |
| Started by | GitHub directly | A webhook sent by GitHub |
| GHCR login | Automatic `GITHUB_TOKEN` | Token saved in Jenkins Credentials |
| Published tags | `latest` and the commit hash | `latest` and `jenkins-` + the commit hash |

After a push to `develop`, both publish `latest`. They build the same code, so it does not matter which one finishes last.

### The Jenkinsfile

A `Jenkinsfile` describes the pipeline as code. It is saved in the repository, so every change to the pipeline is versioned like the rest of the project.

| Stage | What it does |
|---|---|
| Checkout | Downloads the code from GitHub |
| Install Dependencies | Installs `requirements.lock.txt` in a Python 3.11 container, with verified hashes |
| Automated Tests | Runs `python -m pytest -v` |
| Build Docker Image | Builds the image with the project's `Dockerfile` |
| Verify the Container | Starts the image, calls `/health`, then always removes the container |
| Publish to GHCR | Pushes the image, only for the `develop` branch |

If a stage fails, the next ones do not run, so a broken version is never published.

### Start Jenkins

We use the Jenkins server from our MLOps lab, which runs in Docker. From the folder that contains its `docker-compose.yml`:

```powershell
docker compose up -d
```

The dashboard is at http://localhost:8080.

Another Jenkins server also works if it has:
- The Docker command line and access to Docker (`/var/run/docker.sock`).
- The plugins `git`, `github`, `github-branch-source`, `workflow-aggregator`, `docker-workflow`, `credentials-binding` and `pipeline-stage-view`.

**Security:** access to the Docker socket gives Jenkins full control of Docker on the computer. For this reason, Jenkins only builds branches of this repository, never pull requests from forks, and it must not be exposed on the internet.

### Credentials

Add both in **Manage Jenkins → Credentials → System → Global credentials**. They are never written in the code.

| ID | Kind | Content |
|---|---|---|
| `ghcr` | Username with password | GitHub username, and a personal access token (classic) with only the `write:packages` permission |
| `github-webhook` | Secret text | A long random text, also entered in the GitHub webhook |

Create the token with this link, which selects only the required permission: https://github.com/settings/tokens/new?scopes=write:packages

Then, in **Manage Jenkins → System → GitHub → Shared secrets**, select `github-webhook` with the `SHA-256` algorithm. Jenkins then refuses any webhook that is not signed with this secret.

### Create the Job

1. **New Item** → name `smartshop` → **Multibranch Pipeline**. This job type finds the branches by itself and tells the `Jenkinsfile` which branch is being built.
2. **Branch Sources → Add source → GitHub**: select the `ghcr` credential and enter `https://github.com/MohamedHouij03/smartshop`.
3. **Behaviours**:
   - *Discover branches*: choose **All branches**.
   - Remove both *Discover pull requests* behaviours.
   - Add *Filter by name (with wildcards)* and include `develop feature/*`.
4. **Save**. Jenkins scans the repository and builds the branches that contain a `Jenkinsfile`.

### GitHub Webhook

A webhook is a message that GitHub sends after each push. GitHub cannot reach `localhost`, so the message goes through [smee.io](https://smee.io), a relay recommended by GitHub for development. Jenkins itself stays private.

1. Open https://smee.io/new and copy the channel address.
2. Start the relay and keep the window open (Node.js is required):

   ```powershell
   npx smee-client@5.0.0 --url https://smee.io/YOUR_CHANNEL --target http://localhost:8080/github-webhook//
   ```

   The two `/` at the end are needed, because the relay removes one.
3. On GitHub, open **Settings → Webhooks → Add webhook**:
   - **Payload URL:** the smee.io address
   - **Content type:** `application/json`
   - **Secret:** the same text as `github-webhook`
   - **Events:** *Just the push event*

After a push, the relay window must show `POST http://localhost:8080/github-webhook/ - 200`. A `400` means that the two secrets are different. GitHub always shows a green check, because it only sees the answer of smee.io.

Anyone who knows the smee.io address can read the messages, so do not publish it, and use it only for this public project.

### Demonstration

1. Show the `smartshop` job and its branches in the Jenkins dashboard.
2. Push a small change to a `feature/` branch: the build starts by itself, and *Publish to GHCR* is skipped.
3. Merge it into `develop`: all the stages run, and the image appears in the **Packages** section on GitHub.
4. To show the protection, make a test fail on a `feature/` branch: the Docker stages do not run.

## Project Structure

```text
smartshop/
│
├── .github/workflows/
│   └── ci.yml                  CI/CD pipeline
│
├── api/
│   └── app.py                  FastAPI application
│
├── data/
│   ├── train.csv               Training dataset
│   └── test.csv                Test dataset
│
├── models/
│   └── champion/               Exported champion model
│       ├── MLmodel
│       ├── model.pkl
│       ├── conda.yaml
│       ├── python_env.yaml
│       └── requirements.txt
│
├── notebooks/                  Data exploration and model comparison
│
├── training/
│   ├── train_mlflow.py         Model training and MLflow tracking
│   ├── register_champion.py    Champion model registration
│   ├── load_model.py           Loads the champion model
│   ├── lire_runs.py            Compares MLflow runs
│   ├── charger_modele.py       Loads the best run
│   └── train_autolog.py        MLflow autolog example
│
├── tests/
│   ├── test_api.py             API tests
│   └── test_champion.py        Exported champion model tests
│
├── data_preparation.py         Data cleaning and splitting
├── online_shoppers_intention.csv
├── requirements.txt
├── Dockerfile                  Docker image configuration
├── Jenkinsfile                 Jenkins pipeline
└── README.md
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and preparation |
| Scikit-learn | Machine learning and preprocessing |
| MLflow | Experiment tracking and model registry |
| FastAPI | REST API development |
| Pydantic | Input validation |
| Joblib | Loading the exported model |
| Docker | API containerization |
| Pytest | Automated testing |
| GitHub Actions | CI/CD pipeline |
| Jenkins | CI/CD pipeline on our own server |
| GHCR | Docker image registry |

## Future Work

The project can be extended with:
- Automated API deployment.
- Model monitoring and performance tracking.
