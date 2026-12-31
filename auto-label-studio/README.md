# Auto Label Studio

To train your own YOLO model you need photos with labels, and drawing them by hand is slow. Here two models make the first labels. You only correct them, and you get a data set that YOLO can train with.

![The page](results/page.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:9201. Press **Try three sample photos**. The first time, the two models are downloaded (about 45 MB). A graphics card is used if there is one.

## How it works

```
photo -> YOLO26n: what is it, and where? -> boxes -> MobileSAM: exact outline -> you check -> ZIP for training
```

1. **YOLO26n** finds up to 80 kinds of things and gives each a name, a box and a score. If two boxes overlap almost fully ("car" and "truck"), only the better one stays.
2. **MobileSAM** knows no names, but it finds the exact edge of whatever is inside a box.
3. **You check.** Click an object to rename or delete it. If something is missing, draw a rough box around it. MobileSAM finds the outline, also for things YOLO does not know.
4. **Export.** You get boxes or outlines in the YOLO format. Every fifth photo goes into the validation part, so the training is tested on photos it has not seen.

### Which photo first?

Your time is the expensive part. So the photos where the model was least sure come first, and photos where it found nothing come before all others, because it may have missed something. This idea is called active learning.

### Rules in the code

- What a person has saved is never changed by a model again.
- A photo without objects is kept as an example too. The model learns from it what is not an object.
- Photos are saved as new JPEG files, so the GPS position of a phone photo does not end up in the data set.

## Train with it

Unpack the ZIP and run:

```
yolo train model=yolo26n.pt data=data-set/data.yaml epochs=50
```

For outlines use `yolo26n-seg.pt`.

## API

- `POST /api/pictures` with one or more `files` adds photos. `POST /api/pictures/{id}/label` lets the models label one of them, with `{"classes": ["car"]}` only for the things you name.
- `POST /api/pictures/{id}/outline` with `{"box": [x1, y1, x2, y2]}` finds an outline.
- `PUT /api/pictures/{id}` saves the labels of a person. `GET /api/export?shape=box` gives the ZIP.

## Files

```
main.py                 the web server
core/export.py          Files for the training of a YOLO model
core/labels.py          Work on the labels
core/models.py          The two models: YOLO finds objects, SAM draws their outlines
core/settings.py        Folders and limits
core/storage.py         Pictures and labels in SQLite
static/                 the page
samples/                three photos to try
tests/                  the tests
results/                screenshots from the Kaggle run
```

## Results

200 photos of COCO val2017 with 1,206 real objects. The outlines drawn by people are the truth.

| What | Result |
|---|---|
| Objects found | 53% |
| Objects found, without those smaller than 32 × 32 pixels | 69% |
| Drawn labels that are right | 80% |
| Overlap of the outline with the true one (1 is perfect) | 0.78. A plain box reaches 0.57 |
| Time per photo | 0.15 seconds on a Tesla T4 |

**Does it help to look at the least sure photos first?** Yes. The first quarter of the photos holds 51% of all mistakes, the first half 77%. By chance it would be 25% and 50%.

**Outline from a rough box:** 80 boxes that were drawn badly on purpose gave outlines with an overlap of 0.78. The box itself did not get better (0.86 before, 0.84 after).

So the app saves drawing, but not looking: about every second object must still be added by hand.

## Limits

- YOLO26n is the smallest model. It is fast on a normal computer, but it misses small things.
- One outline for each object. A thing that is split in two parts by something in front of it gets one connected outline.
- One person at a time: there are no user accounts.

## Samples

From Wikimedia Commons, CC0 (free to use), made smaller: `bicycles.jpg` is "Atop berm in 2015 Tour de SI jeh.jpg" by Jim.henderson, `cafe-trike.jpg` is "Aq Kafe delivery trike Columbus Circle jeh.jpg" by Jim.henderson, and `desk.jpg` is "Laptop and coffee on a desk.jpg" by Lauren Mancke.
