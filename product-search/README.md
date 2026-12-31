# Product Search

Find a product by a photo, by words, or by both together: a photo of a blue bag and the words "but in red". The sample shop has 48 drawn products, and you can add photos of your own.

![The page with search results](results/page.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:9205 with the simple search, which needs no download. In the settings at the bottom you can switch **CLIP** on. It is downloaded once (about 600 MB) and runs on your own computer, a graphics card is not needed.

## How it works

| | Simple search | CLIP |
|---|---|---|
| Photo | compares colours and rough shapes | knows what is in the picture |
| Words | looks for them in the product names | understands "something to sit on" |
| Start | at once | after the download |

1. **Pictures become numbers.** Each product photo is turned into a list of numbers once, and the list is saved. Similar pictures have similar numbers. CLIP gives 512 numbers, and it puts words into the same space, so a sentence can be compared with a picture.
2. **Search.** The question is turned into numbers too and compared with every product. For some thousand products this takes a few milliseconds, so no vector database is needed.
3. **Mix photo and words.** Picture scores are around 0.7 and word scores around 0.2. Added up like that, the picture would always win. So for each of the two the app first asks "how far above the average of the shop is this product?", and only then adds them.
4. **Filters** for kind and price are exact rules. A model should not guess a price.

## Files

```
main.py              the web server
core/settings.py     folders and limits
core/embedding.py    the two searches: simple and CLIP
core/shop.py         stores the products and finds the best ones
core/drawings.py     draws the sample products
static/              the page
tests/               tests, with a test photo in tests/images
results/             screenshots from the Kaggle run
```

## API

- `POST /api/search` with `text`, a photo as `file`, or both. Also `photo_weight`, `kind`, `max_price` and `limit`.
- `POST /api/products` with photos as `files` adds products. The file name becomes the name.
- `POST /api/search-with/clip` switches CLIP on.

## Results

2,000 real products of a public fashion catalogue. The number says which part of the first ten results fits. *Simple* is the search without a model, by words and colours.

| Search | Simple | CLIP |
|---|---|---|
| Kind and colour in words, for example "blue shirt" (60 questions) | **0.60** | 0.48 |
| Other words, which are not in the product name (30) | 0.14 | **0.66** |
| With a photo, the same kind (100) | 0.58 | **0.78** |
| With a photo and a new colour (73) | **0.59** | 0.41 |
| Time for a question in words | 12 ms | 34 ms |

CLIP is not simply better. It understands words that nobody wrote into the catalogue, and it understands photos. But when the shop already knows the colour, the simple search is better. A good shop would use both.

## Limits

- CLIP learned mostly from English texts. Other languages work badly.
- It is good at "what" and weak at counting, small text and exact brands.
- The numbers of all products are in memory. For millions of products you would use a vector database.

## Test photo and samples

The sample products are drawn by `core/drawings.py`. `tests/images/desk.jpg` is "Laptop and coffee on a desk.jpg" by Lauren Mancke, Wikimedia Commons, CC0.
