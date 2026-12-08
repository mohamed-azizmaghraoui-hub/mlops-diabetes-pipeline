import argparse
import os
import subprocess
import sys

from prefect import flow, task

from main import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

REPO_URL = "https://github.com/mohamed-azizmaghraoui-hub/mlops-diabetes-pipeline.git"
# ==========================================
# CONFIGURATION DOCKER
# ==========================================

DOCKER_USERNAME = "aziz12111"
DOCKER_IMAGE = "mlops-diabetes-pipeline"
DOCKER_TAG = "latest"

FULL_IMAGE_NAME = f"{DOCKER_USERNAME}/{DOCKER_IMAGE}:{DOCKER_TAG}"
CONTAINER_NAME = "diabetes-api"
# ==========================================
# 1. TACHES DE CONTROLE DU CODE
# ==========================================


@task(name="Récupération du projet depuis Git")
def fetch_repo_task():
    if os.path.isdir(".git"):
        subprocess.run(["git", "pull", "--ff-only"], check=True)
    else:
        subprocess.run(["git", "clone", REPO_URL], check=True)


@task(name="Installation des dépendances")
def install_dependencies_task():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


@task(name="Formatage du code avec Black")
def format_code_task():
    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
        "app.py",
    ]
    subprocess.run(
        [sys.executable, "-m", "black"] + files,
        check=True,
    )


@task(name="Vérification de la qualité avec Flake8")
def check_code_quality_task():
    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
        "app.py",
    ]
    subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=100"] + files,
        check=True,
    )


@task(name="Vérification de la sécurité avec Bandit")
def check_code_security_task():
    files = [
        "model_pipeline.py",
        "main.py",
        "pipeline_prefect.py",
        "app.py",
    ]
    subprocess.run(
        [sys.executable, "-m", "bandit", "-lll", "-iii"] + files,
        check=True,
    )


@task(name="Exécution des tests unitaires avec Pytest")
def run_tests_task():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"],
        check=True,
    )


# ==========================================
# 2. TACHES MACHINE LEARNING
# ==========================================


@task(name="Préparation des données")
def prepare_data_task():
    return prepare_data()


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarde du modèle")
def save_model_task(models):
    best_model = models["Forêt aléatoire"]
    save_model(best_model)


@task(name="Chargement du modèle")
def load_model_task():
    return load_model()


@task(name="Évaluation du modèle")
def evaluate_model_task(models, X_test, y_test):
    return evaluate_model(models, X_test, y_test)


@task(name="Prédiction")
def prediction_task(model, X_test):
    predictions = model.predict(X_test)
    print("\nExemples de prédictions :")
    print(predictions[:10])
    return predictions


# ==========================================
# 3. TACHE API
# ==========================================


@task(name="Lancement de l'API FastAPI")
def run_api_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        check=True,
    )


# ==========================================
# 3. TACHES DOCKER
# ==========================================

@task(name="Construction de l'image Docker")
def build_docker_image_task():
    subprocess.run(
        ["docker", "build", "-t", FULL_IMAGE_NAME, "."],
        check=True,
    )
    print(f"Image construite : {FULL_IMAGE_NAME}")


@task(name="Publication de l'image sur Docker Hub")
def push_docker_image_task():
    subprocess.run(
        ["docker", "push", FULL_IMAGE_NAME],
        check=True,
    )
    print(f"Image publiée : {FULL_IMAGE_NAME}")


@task(name="Lancement du conteneur Docker")
def run_docker_container_task():
    # Supprimer l'ancien conteneur s'il existe
    subprocess.run(
        ["docker", "rm", "-f", CONTAINER_NAME],
        check=False,
        capture_output=True,
    )

    # Lancer le nouveau conteneur
    subprocess.run(
        [
            "docker", "run",
            "-d",
            "--name", CONTAINER_NAME,
            "-p", "8000:8000",
            FULL_IMAGE_NAME,
        ],
        check=True,
    )

    print(f"Conteneur lancé : {CONTAINER_NAME}")
    print("API disponible sur http://localhost:8000")

# ==========================================
# 4. DEFINITION DES FLOWS
# ==========================================


@flow(name="code")
def code_flow():
    fetch_repo_task()
    install_dependencies_task()





    format_code_task()
    check_code_quality_task()
    check_code_security_task()
    run_tests_task()


@flow(name="all")
def all_flow():
    # Vérification du code avant le pipeline ML
    code_flow()

    X_train, X_test, y_train, y_test = prepare_data_task()

    models = train_model_task(X_train, y_train)

    save_model_task(models)

    results = evaluate_model_task(models, X_test, y_test)

    best_model = load_model_task()

    prediction_task(best_model, X_test)

    return results


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()

    models = train_model_task(X_train, y_train)

    save_model_task(models)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    models = {"Forêt aléatoire": model}

    results = evaluate_model_task(models, X_test, y_test)

    prediction_task(model, X_test)

    return results


@flow(name="api")
def api_flow():
    run_api_task()

@flow(name="cd")
def cd_flow():
    build_docker_image_task()
    push_docker_image_task()
    run_docker_container_task()


# ==========================================
# 5. LANCEMENT DEPUIS LE TERMINAL
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Pipeline Machine Learning avec Prefect"
    )

    parser.add_argument(
        "--flow",
	choices=["all", "code", "entrainement", "train", "evaluate", "api", "cd"],
        default="all",
        help="Flow à exécuter",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow in ["entrainement", "train"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "api":
        api_flow()
    elif args.flow == "cd":
        cd_flow()
