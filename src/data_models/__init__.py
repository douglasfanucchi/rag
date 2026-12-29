from pathlib import Path
from pydantic import BaseModel, ValidationError
from .minimal_source import MinimalSource
from .rag_dataset import RagDataset, UnansweredQuestion, AnsweredQuestion
from .search_models import (
    MinimalSearchResults,
    MinimalAnswer,
    StudentSearchResultAndAnswer,
    StudentSearchResults
)


def load_model(file: str, model: BaseModel) -> BaseModel:
    try:
        return model.model_validate_json(
            Path(file).read_text("utf-8")
        )
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(
            f"It couldn't read file {file}: {e}"
        ) from e
    except ValidationError as e:
        raise ValueError(
            f"Invalid file format {file}: {e}"
        ) from e


__all__ = [
    "MinimalSource",
    "UnansweredQuestion",
    "AnsweredQuestion",
    "RagDataset",
    "MinimalSearchResults",
    "MinimalAnswer",
    "StudentSearchResultAndAnswer",
    "StudentSearchResults",
    "load_model",
]
