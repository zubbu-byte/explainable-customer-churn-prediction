from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from pymongo import DESCENDING, MongoClient

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSONL_PATH = PROJECT_ROOT / "data" / "predictions_log.jsonl"
logger = logging.getLogger(__name__)


class PredictionStore:
    """Persist prediction records to MongoDB with automatic JSONL fallback."""

    def __init__(
        self,
        mongo_uri: str | None = None,
        db_name: str = "churn_xai",
        collection_name: str = "predictions",
        jsonl_path: Path = DEFAULT_JSONL_PATH,
    ):
        self.mongo_uri = mongo_uri or os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        self.db_name = db_name
        self.collection_name = collection_name
        self.jsonl_path = Path(jsonl_path)
        self._warned = False
        self._client: MongoClient | None = None
        self._collection = None

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            logger.warning(message)
            self._warned = True

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        self._client = client
        self._collection = client[self.db_name][self.collection_name]
        return self._collection

    def is_mongo_connected(self) -> bool:
        """Check MongoDB reachability without raising."""
        try:
            if self._client is not None:
                self._client.admin.command("ping")
                return True
            self._get_collection()
            return True
        except Exception as exc:
            self._client = None
            self._collection = None
            self._warn_once(
                f"MongoDB unavailable ({exc}); falling back to {self.jsonl_path}"
            )
            return False

    def save_prediction(self, inputs: dict, outputs: dict) -> dict:
        """Store {timestamp_utc, inputs, outputs} in MongoDB or JSONL fallback."""
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": inputs,
            "outputs": outputs,
        }
        try:
            col = self._get_collection()
            col.insert_one(dict(record))
        except Exception as exc:
            self._client = None
            self._collection = None
            self._warn_once(
                f"MongoDB write failed ({exc}); logging predictions to {self.jsonl_path}"
            )
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record

    def get_history(self, limit: int = 20) -> list[dict]:
        """Retrieve most recent prediction records from MongoDB or JSONL fallback."""
        try:
            col = self._get_collection()
            docs = list(
                col.find({}, {"_id": 0})
                .sort("timestamp_utc", DESCENDING)
                .limit(limit)
            )
            return docs
        except Exception as exc:
            self._client = None
            self._collection = None
            self._warn_once(
                f"MongoDB read failed ({exc}); reading history from {self.jsonl_path}"
            )
            if not self.jsonl_path.exists():
                return []
            lines = [
                line.strip()
                for line in self.jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            records = [json.loads(line) for line in lines[-limit:]]
            records.reverse()
            return records
