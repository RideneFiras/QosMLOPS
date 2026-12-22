# 5G Throughput Prediction

Predicts how fast a 5G connection will be from signal measurements, and explains why. Our integrated project at [Esprit School of Engineering](https://esprit.tn/).

![Uploading a CSV file and getting a prediction](assets/gif.gif)

This repository holds the pipeline, the API and a simple test page. The public front end is in [SpeedSense_Front](https://github.com/RideneFiras/SpeedSense_Front), and the team's experiments are in [Model_Comparaison_PI](https://github.com/RideneFiras/Model_Comparaison_PI).

## What it does

- Takes a CSV file of network measurements and predicts the throughput in Mbit/s.
- Shows which inputs pushed the prediction up or down, using SHAP.
- Turns that into a short written explanation with GPT-4o: a rating, the main causes and some suggestions. It can be saved as a PDF.
- Keeps predictions and explanations in PostgreSQL, so the same explanation isn't generated twice.

![The written explanation next to the prediction page](assets/demo1.png)

## The model

Each of the six team members tried a different type of model on the same data. XGBoost gave the best result.

| Model | RMSE (Mbit/s) | R² |
| --- | --- | --- |
| XGBoost | 9.49 | 0.949 |
| Random forest | 10.05 | 0.942 |
| Kaggle baseline | 10.80 | 0.923 |
| Neural network | 13.58 | 0.905 |

The [full table](https://github.com/RideneFiras/Model_Comparaison_PI) has all eight.

Parameters and scores are logged in MLflow. Scores also go to Elasticsearch, so we could follow them in Kibana. The screenshot is from an earlier version of the model.

![Kibana dashboard with the evaluation scores](assets/elastic_eva.png)

## Run it

With Docker, which starts the app, the database, MLflow and Elasticsearch:

```bash
git clone https://github.com/RideneFiras/QosMLOPS.git
cd QosMLOPS
docker-compose up --build
```

Or locally:

```bash
python -m venv qos
source qos/bin/activate
pip install -r requirements.txt
make all        # prepare the data, train, evaluate
make fastapi    # http://127.0.0.1:8000
```

There are example files to upload in `testinput/`.

Settings go in a `.env` file:

| Variable | Used for |
| --- | --- |
| `DATABASE_URL` | PostgreSQL connection |
| `GITHUB_TOKEN` | GPT-4o through GitHub Models |
| `IS_DOCKER` | `true` when running in a container |

## Where things are

```
app.py               API
main.py              command line for the pipeline
model_pipeline.py    data preparation, training, evaluation
services/            SHAP and the written explanations
static/              test page
Dataset/  Models/    data and trained model
testinput/           example CSV files
```

## Thanks

To our supervisors at Esprit: Rahma Bouraoui, Safa Cherif and Zaineb Labidi.
