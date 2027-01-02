from llm_sdk import Small_LLM_Model
from .data_models import MinimalSource
import numpy as np
from tqdm import tqdm


class AnswerLLM:
    def __init__(self) -> None:
        self._model = Small_LLM_Model()

    def answer(
        self,
        query: str,
        sources: list[MinimalSource],
        max_tokens: int = 200
    ) -> str:
        documents = "".join([
            f"{self._get_source_content(source)}<|end_document>\n\n"
            for source in sources
        ])
        system_message = (
            "<|im_start>system\n"
            "You are an assistant that will answer a given query ONLY based on"
            " the documents provided. The documents are separated by a custom "
            "token <|end_document>.\n"
            "Documents: \n"
            f"{documents}"
            "<|im_end>"
        )
        system_message = (
            "<|im_start>system\n"
            "You are an assistant that will answer a given query ONLY based on"
            " the documents provided. The documents are separated by a custom "
            "token <|end_document>.\n"
            "Documents: \n"
            f"{documents}"
            "<|im_end>"
        )
        chat = (
            f"{system_message}"
            f"<|im_start>user\n"
            f"{query}"
            f"<|im_end>"
            f"<|im_start>assistant\n"
            f"<think>\n\n</think>\n\n"
        )
        input_ids: list[int] = self._model.encode(
            system_message + "\n" + chat
        ).flatten().tolist()
        output_ids: list[int] = []
        next_token: int = -1
        with tqdm(total=max_tokens) as pbar:
            for _ in range(max_tokens):
                logits = self._model.get_logits_from_input_ids(
                    input_ids
                )
                probabilities = self._soft_max(
                    logits,
                    np.float64(0.7)
                )
                top_p = self._top_p(probabilities, 0.8)
                rng = np.random.default_rng()
                next_token = int(rng.choice(len(top_p), p=top_p))
                if next_token == 151645:
                    break
                input_ids.append(next_token)
                output_ids.append(next_token)
                pbar.update(1)
            pbar.total = max_tokens
            pbar.update()
        return str(
            self._model.decode(output_ids)
        )

    def _soft_max(
        self,
        logits: list[float],
        temperature: np.float64
    ) -> np.typing.NDArray:
        scaled = np.array(logits) / temperature
        exponetials = np.exp(scaled - np.max(scaled))
        return np.array(
            np.float64(exponetials / exponetials.sum())
        )

    def _top_p(
        self,
        probabilities: np.typing.NDArray,
        top_p: np.float64
    ) -> np.typing.NDArray:
        masks: np.typing.NDArray = np.zeros_like(probabilities, dtype=np.float64)
        cumulative = np.float64(0)
        for i in np.argsort(-probabilities):
            masks[i] = probabilities[i]
            cumulative += probabilities[i]
            if cumulative >= top_p:
                break
        return masks / masks.sum()

    def _get_source_content(self, source: MinimalSource) -> str:
        with open(source.file_path) as file:
            text = file.read()
        return text[source.first_character_index:source.last_character_index]
