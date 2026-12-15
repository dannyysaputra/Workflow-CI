# Workflow-CI

Continuous training for the bank account opening **fraud detection** model (BAF dataset).
Every change to `MLProject/` (or a manual trigger) retrains the model with an MLflow Project,
stores the run artifacts in this repository, and publishes a serving image to Docker Hub.

## Pipeline (`.github/workflows/ci.yml`)
1. Checkout, set up Python 3.12.7, check environment, install dependencies
2. `mlflow run MLProject` - retrain (RandomForest, tuned hyperparameters)
3. Get the latest MLflow `run_id`, verify the model loads
4. Upload run artifacts to this repo (`artifacts/`)
5. `mlflow models build-docker` -> tag (`latest` + commit SHA) -> push to Docker Hub

Docker image: https://hub.docker.com/r/dannyysaputra/baf-fraud-model

```bash
docker pull dannyysaputra/baf-fraud-model:latest
docker run -p 5001:8080 dannyysaputra/baf-fraud-model:latest
# POST http://localhost:5001/invocations  (MLflow pyfunc scoring protocol)
```

## Structure
```
.github/workflows/ci.yml
MLProject/
  MLproject            # entry point + parameters
  conda.yaml           # Python 3.12.7, mlflow 2.19.0, scikit-learn
  modelling.py         # training script
  baf_preprocessing/   # preprocessed train/test data
  DockerHub.txt        # link to the Docker Hub image
artifacts/             # written by CI: latest model + MLflow artifacts
```

Required repository secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`.

## AI usage disclosure
Built with AI-assisted development (Claude Code), in line with Dicoding Academy's AI-use guidelines.
Every step was reviewed and approved by the author and validated by running it (local `mlflow run`
and the CI pipeline). Commits made with AI assistance carry a `Co-Authored-By` trailer.

## Data license
Derived from the Bank Account Fraud Dataset Suite (NeurIPS 2022, Feedzai), CC BY-NC-SA 4.0,
non-commercial use only.
