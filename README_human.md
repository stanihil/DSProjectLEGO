# Usage


## Training data Labelling
manually labeled dataset using self made photos:
```\projectV1\dataset\generic```

already labeled dataset: 
https://www.kaggle.com/datasets/hbahruz/multiple-lego/data

not pre-labeled
https://mostwiedzy.pl/en/open-research-data/lego-bricks-for-training-classification-network,202309140842198941751-0

auto-labeling and bounding box creation script using YOLO
```\helper\auto_label_yolo.py```


## Object detection

detect object from image of pile and save individual bricks

## Classification

cassify bricks from individual images

## set recommendation
The Streamlit UI connects the detected part list to
`projectV1/UI/webapp/core/recommender.py`. It searches the local
`rebrickable_all_downloads` CSVs for up to 10 complete sets using part numbers
and quantities; colors, spare parts, and minifigs are ignored. A SQLite index
is built automatically the first time and refreshed if the inventory CSV
files change. No API key or network connection is required. Candidate sets
are searched largest-first within the supplied 1–60 part buckets. Change
`MAX_RECOMMENDATIONS` in `webapp/core/recommender.py` to adjust the result
limit.

The standalone command expects a JSON file mapping part numbers to quantities:

```
python helper/set_recommender/set_recommender inventory.json
```

For example, `inventory.json` can contain `{"3001": 2, "3003": 1}`.
 

## UI
[streamlit.io](https://streamlit.io/)

