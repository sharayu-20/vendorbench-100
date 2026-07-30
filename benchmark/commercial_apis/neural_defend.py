"""Neural Defend - DeepScan unified endpoint client.

Uses the /test/unified endpoint which runs liveness, faceswap, and deepfake
checks in a single call and returns a prediction_tag for final classification.
"""

from __future__ import annotations

import mimetypes
from typing import Any

from benchmark.models import ImageSample
from benchmark.base_client import BaseClient


class NeuralDefendClient(BaseClient):
    PROVIDER_NAME = "neural_defend"
    TRACK = "commercial_apis"

    def __init__(self, config, **kwargs) -> None:
        super().__init__(**kwargs)
        self._endpoint = config.endpoint
        self._api_key = config.api_key

    def _call_api(self, sample: ImageSample) -> dict[str, Any]:
        mime_type = mimetypes.guess_type(sample.path)[0] or "application/octet-stream"
        with open(sample.path, "rb") as f:
            files = {"file": (sample.filename, f, mime_type)}
            resp = self._session.post(
                self._endpoint,
                headers={"x-api-key": self._api_key},
                files=files,
                timeout=self.timeout,
            )

        self._check_http_status(resp)
        return resp.json()

    def _normalize(self, raw: dict[str, Any]) -> tuple[str, float]:
        """Normalize Neural Defend unified response.

        Response structure:
        {
          "unified_analysis": {
            "prediction_tag": "FACESWAP" | "DEEPFAKE" | "REAL" | ...,
            "faceswap_check": {"confidence": 0.99, "prediction": "..."},
            "deepfake_check": {"confidence": 0.99, "prediction": "..."},
            "liveness_check": {"confidence": 0.95, "prediction": "Real"},
            "face_confidence": 0.745,
            ...
          }
        }

        prediction_tag is the final classification output.
        """
        analysis = raw.get("unified_analysis", raw)

        tag = str(analysis.get("prediction_tag", "")).upper()

        fake_tags = ("FACESWAP", "DEEPFAKE", "FAKE", "MANIPULATED", "AI_GENERATED")
        real_tags = ("REAL", "GENUINE", "AUTHENTIC")

        if tag in fake_tags:
            prediction = "FAKE"
        elif tag in real_tags:
            prediction = "REAL"
        else:
            prediction = "FAKE" if tag and tag not in real_tags else "REAL"

        # Each sub-check reports confidence in ITS OWN verdict, not P(fake).
        # Reconstruct P(fake) per check (conf if it says fake, else 1 - conf),
        # then take the maximum across checks so the score reflects belief the
        # image is fake rather than belief in whichever label was assigned.
        real_words = ("genuine", "real", "authentic")

        def _p_fake(check: Any) -> float | None:
            if not isinstance(check, dict) or check.get("confidence") is None:
                return None
            conf = float(check.get("confidence", 0) or 0)
            pred = str(check.get("prediction", "")).lower()
            return (1.0 - conf) if pred in real_words else conf

        scores = [
            p for p in (_p_fake(analysis.get("faceswap_check", {})),
                        _p_fake(analysis.get("deepfake_check", {}))) if p is not None
        ]
        if scores:
            confidence = max(scores)
        elif prediction == "FAKE":
            confidence = float(analysis.get("face_confidence", 0.75))
        else:
            confidence = 1.0 - float(analysis.get("face_confidence", 0.25))

        return prediction, round(confidence, 6)
