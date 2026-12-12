"""Service layer for querying MLflow experiments and best-run summaries."""

from mlflow.entities import ViewType
from mlflow.exceptions import MlflowException

from api.core.config import settings
from api.core.exceptions import MLflowConnectionError
from api.core.logging import get_logger
from api.schemas.experiment import BestRunInfo, ExperimentsResponse, ExperimentSummary
from ml_core.model_config import get_mlflow_client

logger = get_logger(__name__)


def list_experiments(primary_metric: str = "val_accuracy") -> ExperimentsResponse:
    """Query MLflow for all active experiments and summarize their best runs."""
    try:
        client = get_mlflow_client(settings.MLFLOW_TRACKING_URI)
        experiments = client.search_experiments(view_type=ViewType.ACTIVE_ONLY)
    except MlflowException as exc:
        raise MLflowConnectionError(
            "Failed to query experiments from MLflow", detail=str(exc)
        ) from exc
    except Exception as exc:
        raise MLflowConnectionError(
            "Unable to reach MLflow tracking server", detail=str(exc)
        ) from exc

    summaries: list[ExperimentSummary] = []
    for exp in experiments:
        try:
            runs = client.search_runs(
                experiment_ids=[exp.experiment_id],
                run_view_type=ViewType.ACTIVE_ONLY,
                max_results=1000,
                order_by=["attributes.start_time DESC"],
            )
        except Exception as exc:
            logger.warning("Failed to list runs for experiment %s: %s", exp.experiment_id, exc)
            runs = []

        finished_runs = [r for r in runs if r.info.status == "FINISHED"]
        best_run_info: BestRunInfo | None = None

        if finished_runs:
            def _metric_sort_key(run_obj) -> tuple[int, float]:
                metrics = run_obj.data.metrics or {}
                if primary_metric in metrics:
                    return (2, float(metrics[primary_metric]))
                if "accuracy" in metrics:
                    return (1, float(metrics["accuracy"]))
                return (0, float(run_obj.info.start_time or 0))

            best_run = max(finished_runs, key=_metric_sort_key)
            best_run_info = BestRunInfo(
                run_id=best_run.info.run_id,
                status=best_run.info.status,
                metrics={k: float(v) for k, v in (best_run.data.metrics or {}).items()},
                params=dict(best_run.data.params or {}),
                start_time=best_run.info.start_time,
            )

        summaries.append(
            ExperimentSummary(
                experiment_id=str(exp.experiment_id),
                name=exp.name,
                lifecycle_stage=exp.lifecycle_stage,
                run_count=len(runs),
                best_run=best_run_info,
            )
        )

    return ExperimentsResponse(experiments=summaries, total=len(summaries))
