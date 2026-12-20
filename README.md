# IntentOps — PyTorch Production Pipeline

A runnable, production-oriented reference project for support-ticket classification: **train → evaluate → package → serve → test**.

Uses a small neural classifier with learned embeddings and masked mean pooling. The bundled synthetic examples cover `account`, `billing`, and `technical`. This is a working engineering project, not a pretrained LLM or a validated customer-support product.

## Quick start

Python 3.11 is the CI and Docker target. The core pipeline is also locally tested on Python 3.9. CPU training takes seconds for the bundled fixture. No API key or dataset download required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m intent_service.pipeline train --data data/train.csv --epochs 20
python -m intent_service.pipeline evaluate --data data/test.csv
python -m uvicorn intent_service.api:app --host 127.0.0.1 --port 8000 --log-config intent_service/logging.json
```

Open <http://localhost:8000/docs> for the interactive API.

```sh
curl http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["refund my payment", "reset my password"]}'
```

Response contains a content-derived `model_version` and ordered predictions with `label` and `score`. Scores are uncalibrated maximum softmax probabilities; they are not reliability guarantees. Unseen or out-of-domain text still receives a label.

## Architecture

```mermaid
flowchart LR
  A[Training CSV] --> B[Train-only vocabulary]
  B --> C[Embedding + masked mean + linear head]
  C --> D[Atomic checkpoint]
  E[Held-out CSV] --> F[Evaluation]
  D --> F
  D --> G[FastAPI startup]
  H[Validated batch] --> G
  G --> I[Versioned predictions]
```

| Capability | Implementation |
| --- | --- |
| Training | Seeded CPU mini-batches, AdamW, clipping, finite-loss checks, JSON epoch logs |
| Resume | Model, optimizer, epoch, shuffle RNG, Torch RNG, seed, batch size, and data fingerprint |
| Evaluation | Accuracy, macro F1, confusion matrix; rejects unknown labels and exact training-file reuse |
| Preprocessing | Lowercase Unicode word splitting; 128-token truncation; padding and unknown IDs |
| Serving | Load once at startup, eval mode, inference mode, bounded batches, schema validation |
| Operations | Liveness/readiness routes, latency/status logs without input texts, model version |
| Packaging | CPU Docker image, non-root user, external read-only model mount, health check |
| CI | Unit/integration tests, train/evaluate smoke test, image build and container prediction |

Vocabulary is built exclusively from training text. Padding is excluded from pooling. Tests verify that batch padding does not change a sentence's prediction.

## Resume training

`--epochs` is the **total target**, not additional epochs. Resume requires identical training rows, seed, and batch size. Keep the same dependency versions for reproducibility. Concurrent training processes must use different output paths.

```sh
python -m intent_service.pipeline train --data data/train.csv --epochs 10
python -m intent_service.pipeline train --data data/train.csv \
  --epochs 20 --resume artifacts/model.pt
```

Checkpoints include optimizer state and are larger than inference-only weights. Loading uses `weights_only=True` and explicit state dictionaries. Load artifacts only from your trusted pipeline. See the [PyTorch serialization tutorial](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

## Bring your own data

Create separate UTF-8 CSV files with `text,label` headers. Every row must contain word-bearing text and a nonempty label; training needs at least two labels. Put examples of every target class in each held-out split.

Split by customer or time when appropriate, and remove duplicate/near-duplicate tickets across splits yourself. The exact-file reuse guard is not a complete leakage detector. The bundled 24 training and 9 held-out synthetic examples only verify functionality. Their metrics do not establish real-world model quality. Tune on a separate validation split and reserve a final test set.

## Docker

Train the artifact first with the quick-start command, then:

```sh
docker build -t intentops:local .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/artifacts:/app/artifacts:ro" intentops:local
```

Use `MODEL_PATH` to change the artifact location. Missing or corrupt artifacts fail startup rather than silently serving random weights. `/health/live` reports process liveness after startup; `/health/ready` reports loaded model readiness. Each server worker loads its own model copy; start with one worker and benchmark your workload.

## Deployment scope

The project supplies training and serving building blocks. It has not been deployed or load-tested against customer traffic. Container build and smoke tests are included in GitHub CI; check their actual run status before releasing.

Put the service behind an authenticated TLS ingress with request-body limits, timeouts, and rate limits. The application bounds batch size and per-text length after JSON parsing; it does not enforce a transport-level body limit. Add your environment's metrics collection and alerting, benchmark concurrency, validate real data, and review dependencies before exposure. GPU training, distributed training, calibrated rejection, model hot reload, and automatic deployment are outside this implementation.

## Layout

```text
intent_service/
  model.py       # Tokenization, vocabulary, encoding, neural model
  pipeline.py    # Training, resumable checkpoints, evaluation CLI
  api.py         # FastAPI application factory and schemas
  logging.json   # Console logging configuration
data/            # Synthetic demonstration splits
tests/           # Numerical, resume, data, startup, and HTTP tests
.github/workflows/ci.yml
Dockerfile
```

Banglay: age test chalao, tarpor train ar evaluate koro. Sheshe API start kore `/docs` theke prediction dekho. Nijer dataset-e use korar age alada validation/test data diye quality measure koro.
