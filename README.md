# Modular LSTM ABSA Scripts

This folder contains a script-based version of the LSTM notebook.

## What is ABSA?

ABSA (Aspect-Based Sentiment Analysis) is a fine-grained NLP task that identifies:

- Aspect terms in text (for example: service, food, price)
- Sentiment for each aspect (positive, neutral, negative, conflict)
- High-level categories discussed in a sentence (food, service, ambience, price, etc.)

Unlike overall sentiment classification, ABSA explains *why* a review is positive or negative.

## Where this solution can be used

This project is useful for customer-feedback intelligence in domains where users mention multiple topics in one review.

Common use cases:

- Restaurants and food delivery: separate complaints about service vs food vs price
- E-commerce product reviews: identify sentiment about quality, packaging, shipping, and support
- Hospitality and travel: track issues related to rooms, staff, amenities, and value
- Product and CX teams: prioritize improvements using category-level sentiment trends

In this repository, the solution is implemented for restaurant reviews using a modular LSTM pipeline and a FastAPI inference service.

## Modules

- `src/core/config.py`: constants, seed setup, and training hyperparameter config.
- `src/data/data_loader.py`: XML parsing into `sentences_df`, `aspects_df`, and `categories_df`.
- `src/data/split_utils.py`: train/validation/test sentence-level splits.
- `src/features/preprocessing.py`: tokenization with spans and BIO label construction.
- `src/features/vocab_utils.py`: vocabulary builder.
- `src/features/task_builders.py`: polarity/category task dataframe builders.
- `src/training/datasets.py`: PyTorch datasets and collate functions.
- `src/training/train_eval.py`: training and evaluation utilities.
- `src/models/lstm_models.py`: `BiLSTMTagger` and `LSTMClassifier`.
- `src/inference/predict.py`: reusable end-to-end prediction helpers.
- `src/analysis/reporting.py`: category polarity and top-term summary helpers.
- `src/persistence/save_utils.py`: model and metadata persistence.
- `src/scripts/pipeline.py`: complete runnable pipeline equivalent to the notebook flow.
- `src/api/app.py`: FastAPI app with a simple frontend and inference endpoints.

## Run

From workspace root:

```bash
python -m src.scripts.pipeline --xml Restaurants_Train_v2.xml --model-dir absa_lstm_models
```

Optional arguments:

- `--seed 42`
- `--model-dir <path>`
- `--xml <path-to-xml>`

## Output Locations

After running the training pipeline, files are saved in the selected `--model-dir` (default: `absa_lstm_models`).

Default artifact locations:

- Models:
	- `absa_lstm_models/bilstm_bio.pt`
	- `absa_lstm_models/lstm_polarity.pt`
	- `absa_lstm_models/lstm_category.pt`
- Labels and vocab metadata:
	- `absa_lstm_models/vocabs_and_labels.json`
- Combined evaluation results:
	- `absa_lstm_models/results.txt`

## FastAPI Demo

Train models first (so model files exist in `absa_lstm_models`), then run:

```bash
uvicorn src.api.app:app --reload
```

Open:

- `http://127.0.0.1:8000` for the UI
- `http://127.0.0.1:8000/docs` for Swagger docs

Useful API routes:

- `GET /api/health`
- `GET /api/samples`
- `POST /api/analyze`

## Acknowledgment

All implementation decisions, code integration, and result validation were reviewed and finalized by the author.
