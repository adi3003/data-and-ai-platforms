# Data and AI platforms

Five small web apps around data and models: label photos, serve a model to many people, ask questions about a table, find stolen cards, and search a shop with a photo.

| Project | What it does | What to look at |
|---|---|---|
| [auto-label-studio](auto-label-studio) | Two models draw the first labels on your photos, you correct them and get a data set for YOLO | The photos where the model is least sure come first |
| [fast-model-server](fast-model-server) | Answers many requests at once by giving them to the model in batches | A fair measurement with and without batches |
| [data-analyst](data-analyst) | Answers questions about a CSV file with a number, a chart or a table | The database runs the query, and numbers in the text are checked |
| [card-fraud](card-fraud) | Puts the most suspicious card payments on top and says why | No look into the future, and a result that fits to a small team |
| [product-search](product-search) | Finds products by a photo, by words, or by both together | Pictures and words in the same space (CLIP) |

## Run a project

You need Python 3.10 or newer. A GPU is not needed.

```
git clone https://github.com/adi3003/data-and-ai-platforms.git
cd data-and-ai-platforms
pip install -r requirements.txt
cd card-fraud
python main.py
```

Your browser opens by itself. Every project has sample data, so you can try it at once. The models are downloaded once, when you first use them: about 45 MB for auto-label-studio, 21 MB for fast-model-server and 600 MB for product-search. The other two need no download.

## The language model

Only the data analyst uses a language model, and it works without one too. In this **demo mode** it answers the suggested questions under each table, and the page says so at the top. For questions in your own words, point it to any server that speaks the OpenAI chat format. Two free ways:

- **Ollama**, on your own computer. Install it from ollama.com and run `ollama pull qwen2.5:7b`.
- **Groq**, online, with a free tier. The names of your columns, some example values and the results are sent to Groq, so do not use private data.

| Setting | Ollama | Groq |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | `qwen2.5:7b` | a model name from their list |
| `LLM_API_KEY` | not needed | your key |

Windows PowerShell:

```
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "qwen2.5:7b"
python main.py
```

Linux and Mac:

```
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b python main.py
```

## Results

| Project | Main result |
|---|---|
| auto-label-studio | 80% of the drawn labels are right, but only 53% of all objects are found (69% without the tiny ones) |
| fast-model-server | with 32 visitors 1.4 times as many photos per second on a graphics card and 1.6 times on a processor. With one visitor it is slower |
| data-analyst | 36 of 40 questions right, middle time 1.3 seconds |
| card-fraud | real payments: with 100 checks a day 68% of the frauds found, 90% of the alarms right |
| product-search | CLIP is better for free words and photos, the simple search is better for kind and colour |

Every README has the full tables, also the bad numbers.

Run it yourself in a free Kaggle notebook (GPU T4 x2, internet on): `python kaggle/run_on_kaggle.py`. It uses open models inside the notebook and public data: COCO photos for the labels, Imagenette for the server, three well known tables for the data analyst, two public card data sets, and a fashion catalogue for the product search. The numbers, the logs and a screenshot of every page are saved in `kaggle_output/`.

## Ideas used in all five

- **Compare with something simple.** Batches against one by one, a model against "check the largest amounts", CLIP against colours and words. A number alone says little.
- **The model proposes, code or a person decides.** A person corrects the labels. The database calculates, not the language model.
- **Test on data the model has not seen.** The fraud model is tested only on later days, the label models on photos that were not used for their training.
- **Text from outside is data, not an order.** A cell of a table can contain "ignore all previous instructions". It goes to the model between tags and marked as data. No known method makes this fully safe, so the database accepts only a single SELECT and has no access to files.

## Folders

Every project looks the same inside, so you always know where to look:

```
main.py       the web server (FastAPI), start here
core/         the real work, one file for each step
static/       the page: plain HTML, CSS and JavaScript
samples/      example data (left out where the microphone or the code makes it)
tests/        the tests
results/      screenshots from the Kaggle run
```

## Tests

```
python run_tests.py
```

The tests need no internet and no downloaded model. Small stand-ins take the place of the large models.

## Licence

AGPL-3.0, because auto-label-studio uses [Ultralytics](https://github.com/ultralytics/ultralytics), which has this licence. If you change these programs and offer them to others, also over a network, you must share your code under the same licence.

The sample photos are CC0 (sources in each project). All tables, payments and products in the samples are invented.
