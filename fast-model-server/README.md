# Fast Model Server

A model is quick for one visitor. What happens when 50 come at the same time? This server collects their photos for a few milliseconds and gives them to the model in one step. The page lets you measure the difference on your own computer.

![The page](results/page.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:9202. Try a photo, then press **Compare**. The first time, the model is downloaded (about 21 MB). A graphics card is used if there is one.

## How it works

```
photo -> open and make small (many at once) -> queue -> collect up to 32 -> model, one step -> everybody gets their own answer
```

- **Batching.** A graphics card needs almost the same time for 32 photos as for one. The first photo in the queue waits at most 5 milliseconds for others. When the server is busy there is no extra wait, because the next photos are already there.
- **Saying no.** If 128 photos are waiting, a new request gets the answer 503 "try again in a moment" at once. Without a limit the queue gets longer and longer, and in the end everybody waits too long.
- **Not blocking.** The model runs in another thread, so the server can accept new requests during that time.
- **Opening photos fast.** The model sees only 224 pixels. A JPEG can be opened directly at a half or a quarter of its size, and this saves most of the time for large photos.

"One by one" uses the same code with a batch size of 1, so the comparison is fair. The load test runs as a second program. Inside the server it would slow down what it measures.

You can also start it by hand while the server is running:

```
python main.py --load-test batch --clients 32 --requests 500
```

## API

- `POST /api/classify` with a `file` returns the five best names. `?mode=single` leaves out the batching.
- `POST /api/load-test` with `mode`, `clients` and `requests` returns photos per second, waiting times and the average batch.
- `GET /api/health` shows how many requests are waiting.

## Files

```
main.py                 the web server
core/batching.py        The queue that makes batches
core/classifier.py      The model: photo in, names out
core/measure.py         Many visitors at once, to measure the server
core/settings.py        Folders and limits of the server
static/                 the page
samples/                three photos to try
tests/                  the tests
results/                screenshots from the Kaggle run
```

## Results

**Right answers:** 80% for 500 photos of Imagenette, and 97% have the right name among the best five. 100 photos gave the same answer alone and in a batch.

**Speed**, photos per second. *Alone* means that every photo is calculated by itself:

| Visitors at the same time | Alone | In batches | Photos in a batch | Middle wait alone → batches |
|---|---|---|---|---|
| Tesla T4, 1 | 47 | 37 | 1.0 | 20 → 26 ms |
| Tesla T4, 8 | 82 | 107 | 3.6 | 97 → 72 ms |
| Tesla T4, 32 | 82 | 115 | 11.4 | 385 → 267 ms |
| Tesla T4, 64 | 81 | 67 | 1.7 | 780 → 599 ms |
| processor, 1 | 24 | 21 | 1.0 | 40 → 46 ms |
| processor, 32 | 23 | 37 | 13.3 | 1378 → 836 ms |

What I learned from this:

- For one visitor batches are slower, because the server waits a moment for a second photo.
- For 8 to 32 visitors they help, but only by 30 to 60%. The model is small, so opening the JPEG files takes most of the time, and batches do not help there.
- With 64 visitors it got worse, and the slowest 5% waited 2.8 seconds. The batches were almost empty there. I did not find out for certain why. The test visitors use the same 4 processor cores as the server, so this may be a limit of the test.

**Too many visitors:** with 256 at once, 1,242 photos were answered and 1,758 were refused at once with a clear message. Afterwards the server worked normally.

## Limits

- On a normal processor batches help little, because it cannot work on many photos in parallel. Sometimes they do not help at all.
- The visitors of the load test run on the same computer and need a part of its power. The numbers compare the two ways, they are not a record.
- One process, one model. For more than one graphics card you would start several servers behind a load balancer.

## Samples and model

The photos are from Wikimedia Commons, CC0, made smaller: `bicycles.jpg` is "Atop berm in 2015 Tour de SI jeh.jpg" and `cafe-trike.jpg` is "Aq Kafe delivery trike Columbus Circle jeh.jpg", both by Jim.henderson; `desk.jpg` is "Laptop and coffee on a desk.jpg" by Lauren Mancke. The model is MobileNetV3 Large from torchvision, trained on ImageNet.
