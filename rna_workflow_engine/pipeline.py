# # pipeline.py
# from pathlib import Path

# import torch
# import typer
# from loguru import logger
# from sklearn.model_selection import train_test_split

# from rna_workflow_engine.config import FIGURES_DIR
# from rna_workflow_engine.dataset import fetch_dataset
# from rna_workflow_engine.experiments.mlflow_utils import (end_run, log_figure,
#                                                           log_metrics,
#                                                           log_model,
#                                                           log_params,
#                                                           start_run)
# from rna_workflow_engine.modeling.evaluator import evaluate_model
# from rna_workflow_engine.modeling.hyperparam_optimization import \
#     optimize_hyperparams
# from rna_workflow_engine.modeling.train import train_model
# from rna_workflow_engine.plots import (plot_confusion_matrix, plot_loss_curve)

# from rna_workflow_engine.dataset import load_dataset_split


# app = typer.Typer()


# @app.command()
# def run_pipeline(
#     dataset_name: str = typer.Option(
#         "iris", help="Nome do dataset: iris, diabetes, titanic, wine."
#     ),
#     # dataset_name: str = typer.Option(..., help="Nome do dataset"),
#     experiment_name: str = typer.Option(
#         "MLP_Classification", help="Nome do experimento MLflow"),
#     run_name: str = typer.Option(None, help="Nome do run MLflow"),
#     optimize_hyperparams_flag: bool = typer.Option(
#         True, help="Executar otimização de hiperparâmetros")
# ):
#     logger.info(f"Iniciando pipeline para dataset '{dataset_name}'")

#     # 1️⃣ Carrega dataset já dividido
#     X_train, X_val, y_train, y_val, input_dim, output_dim = load_dataset_split(dataset_name)

#     # 2️⃣ Inicia run MLflow
#     run = start_run(experiment_name=experiment_name, run_name=run_name)

#     try:
#         # 3️⃣ Otimização de hiperparâmetros
#         if optimize_hyperparams_flag:
#             logger.info("Otimizando hiperparâmetros...")
#             best_params = optimize_hyperparams(X_train, y_train, n_trials=20)
#         else:
#             # Valores default
#             best_params = {"hidden1": 64, "hidden2": 32,
#                            "dropout": 0.2, "lr": 1e-3}

#         log_params(best_params)

#         # 4️⃣ Treinamento final
#         logger.info("Treinando modelo final...")
#         model, train_losses, val_losses = train_model(
#             X_train=X_train,
#             y_train=y_train,
#             X_val=X_val,
#             y_val=y_val,
#             input_dim=input_dim,
#             output_dim=output_dim,
#             hidden1=best_params["hidden1"],
#             hidden2=best_params["hidden2"],
#             dropout=best_params["dropout"],
#             lr=best_params["lr"],
#             epochs=50, # Poderia chamar EarlyStopping
#             batch_size=32,
#             device="cpu"
#         )

#         # 5️⃣ Logging de métricas usando evaluator
#         metrics, y_val_preds = evaluate_model(
#             model=model,
#             X=X_val,
#             y=y_val,
#             task="classification",
#             device="cpu"
#         )
#         log_metrics(metrics)
#         logger.info(f"Métricas de validação logadas: {metrics}")

#         # 6️⃣ Logging do modelo
#         log_model(
#             model=model,
#             model_name=f"{dataset_name}_MLP_Model",
#             X_sample=X_val.head(5),
#             y_sample=y_val_preds[:5],
#             metadata={
#                 "dataset": dataset_name,
#                 "task": "classification",
#                 "metrics": metrics
#             }
#         )

#         # 7️⃣ Geração de plots
#         loss_plot_path = FIGURES_DIR / f"{dataset_name}_loss_curve.png"
#         plot_loss_curve({"train_loss": train_losses,
#                         "val_loss": val_losses}, save_path=loss_plot_path)

#         cm_plot_path = FIGURES_DIR / f"{dataset_name}_confusion_matrix.png"
#         plot_confusion_matrix(y_val, y_val_preds, save_path=cm_plot_path)

#         log_figure(path=loss_plot_path)
#         log_figure(path=cm_plot_path)

#     finally:
#         # 8️⃣ Finaliza run MLflow
#         end_run()
#         logger.success("Pipeline concluído com sucesso!")


# if __name__ == "__main__":
#     app()

import typer
import torch
from loguru import logger
from rna_workflow_engine.config import FIGURES_DIR
from rna_workflow_engine.dataset import load_dataset_split
from rna_workflow_engine.experiments.mlflow_utils import (
    start_run, end_run, log_params, log_metrics, log_model, log_figure
)
from rna_workflow_engine.modeling.train import train_model
from rna_workflow_engine.modeling.evaluator import evaluate_model
from rna_workflow_engine.modeling.hyperparam_optimization import optimize_hyperparams
from rna_workflow_engine.plots import plot_loss_curve, plot_confusion_matrix


app = typer.Typer()


@app.command()
def run_pipeline(
    dataset_name: str = typer.Option(
        "iris", help="Nome do dataset: iris, diabetes, titanic, wine."
    ),
    experiment_name: str = typer.Option(
        "MLP_Classification", help="Nome do experimento MLflow"
    ),
    run_name: str = typer.Option(None, help="Nome do run MLflow"),
    optimize_hyperparams_flag: bool = typer.Option(
        True, help="Executar otimização de hiperparâmetros"
    ),
    hidden_layers: list[int] = typer.Option(
        [64, 32],
        "--hidden-layers",
        help="Lista de camadas ocultas do MLP. Exemplo: --hidden-layers 128 64 32",
        show_default=True
    ),
    dropout: float = typer.Option(
        0.2, help="Taxa de dropout"
    ),
    lr: float = typer.Option(
        1e-3, help="Taxa de aprendizado (learning rate)"
    ),
    epochs: int = typer.Option(
        50, help="Número de épocas de treinamento"
    ),
    batch_size: int = typer.Option(
        32, help="Tamanho do batch"
    ),
    device: str = typer.Option(
        "cpu", help="Dispositivo de execução (cpu ou cuda)"
    )
):
    """
    Executa o pipeline completo de treinamento, avaliação e logging no MLflow
    para modelos MLP configuráveis.
    """

    logger.info(f"Iniciando pipeline para dataset '{dataset_name}' com camadas {hidden_layers}")

    # 1️⃣ Carrega dataset já dividido
    X_train, X_val, y_train, y_val, input_dim, output_dim = load_dataset_split(dataset_name)

    # 2️⃣ Inicia run MLflow
    run = start_run(experiment_name=experiment_name, run_name=run_name)

    try:
        # # 3️⃣ Otimização de hiperparâmetros (ou usa parâmetros fixos)
        # if optimize_hyperparams_flag:
        #     logger.info("Otimizando hiperparâmetros...")
        #     best_params = optimize_hyperparams(X_train, y_train, n_trials=20)
        # else:
        #     best_params = {
        #         "hidden_layers": hidden_layers,
        #         "dropout": dropout,
        #         "lr": lr
        #     }

        # log_params(best_params)

        # # 4️⃣ Treinamento do modelo
        # logger.info("Treinando modelo MLP...")
        # model, train_losses, val_losses = train_model(
        #     X_train=X_train,
        #     y_train=y_train,
        #     X_val=X_val,
        #     y_val=y_val,
        #     input_dim=input_dim,
        #     output_dim=output_dim,
        #     hidden_layers=best_params["hidden_layers"],
        #     dropout=best_params["dropout"],
        #     lr=best_params["lr"],
        #     epochs=epochs,
        #     batch_size=batch_size,
        #     device=device
        # )
        # 3️⃣ Otimização de hiperparâmetros
        if optimize_hyperparams_flag:
            logger.info("Otimizando hiperparâmetros...")
            best_params = optimize_hyperparams(X_train, y_train, n_trials=20)
        else:
            # Valores default
            best_params = {"n_layers": 2, "hidden_1": 64, "hidden_2": 32, "dropout": 0.2, "lr": 1e-3}

        # Monta a lista de hidden_layers
        hidden_layers = [best_params[f"hidden_{i+1}"] for i in range(best_params["n_layers"])]

        log_params(best_params)

        # 4️⃣ Treinamento final
        logger.info("Treinando modelo final...")
        model, train_losses, val_losses = train_model(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_layers=hidden_layers,  # ✅ aqui usamos a lista
            dropout=best_params["dropout"],
            lr=best_params["lr"],
            epochs=50,
            batch_size=32,
            device="cpu"
)

        # 5️⃣ Avaliação
        metrics, y_val_preds = evaluate_model(
            model=model,
            X=X_val,
            y=y_val,
            task="classification",
            device=device
        )
        log_metrics(metrics)
        logger.info(f"Métricas de validação: {metrics}")

        # 6️⃣ Logging do modelo (com input_example e assinatura)
        log_model(
            model=model,
            model_name=f"{dataset_name}_MLP_Model",
            X_sample=X_val.head(5),
            y_sample=y_val_preds[:5],
            metadata={
                "dataset": dataset_name,
                "task": "classification",
                "metrics": metrics
            }
        )

        # 7️⃣ Geração e logging de plots
        loss_plot_path = FIGURES_DIR / f"{dataset_name}_loss_curve.png"
        plot_loss_curve({"train_loss": train_losses, "val_loss": val_losses}, save_path=loss_plot_path)

        cm_plot_path = FIGURES_DIR / f"{dataset_name}_confusion_matrix.png"
        plot_confusion_matrix(y_val, y_val_preds, save_path=cm_plot_path)

        log_figure(path=loss_plot_path)
        log_figure(path=cm_plot_path)

    finally:
        # 8️⃣ Finaliza run MLflow
        end_run()
        logger.success("Pipeline concluído com sucesso!")


if __name__ == "__main__":
    app()
