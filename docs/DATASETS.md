# Datasets

Large files are downloaded locally and are not committed.

## Open Bandit Dataset

- Source: https://research.zozo.com/data.html
- Paper: Saito, Aihara, Matsutani, Narita, arXiv:2008.07146
- License: CC BY 4.0, stated in the paper and in the README inside the archive
- Schema: timestamp, item_id, position, click, propensity_score, hashed user features, item context
- Propensity: provided by the data collectors
- Use: logged bandit feedback and OPE
- Download: https://research.zozo.com/data_release/open_bandit_dataset.zip (413 MB), saved as `data/raw/obd_full/open_bandit_dataset.zip`
- Used here: the full release, all three campaigns. Only the columns the evaluation needs are read, straight from the zip.

## Yahoo R6A

- Source: Yahoo Webscope R6A
- Access: academic Webscope agreement, redistribution forbidden
- Save the daily `.gz` files in `data/raw/yahoo_r6a/`, then run `make public-data`
- Use: replay evaluation of random, UCB1, and LinUCB article selection
- Not run on the real data. The code is tested on generated files in the published layout.

## Criteo Uplift

- Source: https://huggingface.co/datasets/criteo/criteo-uplift
- Paper: Diemert, Betlei, Renaudin, Amini, "A Large Scale Benchmark for Uplift Modeling", AdKDD 2018
- License: CC BY-NC-SA 4.0, so no commercial use
- Schema: anonymized features, binary treatment, visit, conversion, exposure
- Use: randomized uplift. This is campaign data, not an online bandit log.
- File: `data/raw/criteo/criteo-research-uplift-v2.1.csv.gz`
- Used here: all 13,979,592 rows. The slowest learner needs about 45 minutes.

## Hillstrom

- Source: MineThatData blog, 20 March 2008
- File: http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv
- Save as: `data/raw/hillstrom.csv`
- License: no formal license stated by the publisher
- Schema: customer attributes, three-arm email assignment, visit, conversion, spend
- Use: randomized email uplift

## Upworthy Research Archive

- Source: https://osf.io/jd64p/, folder `upworthy-archive-datasets`
- Paper: Matias, Munger, Aubin Le Quere, Ebersole, "The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media", Scientific Data 2021
- License: CC BY 4.0
- Schema: one row per headline and image in a test, with its viewers and clicks. No data about single visitors.
- Files: the exploratory, confirmatory, and holdout packages of 03.12.2020 (95 MB together), saved in `data/raw/upworthy/`
- Known problem: the authors [doubt the randomization](https://upworthy.natematias.com/2024-06-upworthy-archive-update.html) between 25 June 2013 and 10 January 2014. Those tests are left out.
- Use: replay of bandits on real A/B tests
- Used here: every other test in which each headline had at least 1,000 viewers

```bash
cd data/raw && mkdir -p upworthy && cd upworthy
curl -L https://osf.io/download/3vqmp/ -o upworthy-archive-exploratory-packages-03.12.2020.csv
curl -L https://osf.io/download/vy8mj/ -o upworthy-archive-confirmatory-packages-03.12.2020.csv
curl -L https://osf.io/download/ynf3k/ -o upworthy-archive-holdout-packages-03.12.2020.csv
```

## Online Retail II

- Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Citation: Chen, D. (2012), Online Retail II, UCI Machine Learning Repository, https://doi.org/10.24432/C5CG6D
- License: CC BY 4.0
- Schema: invoice lines of a UK online gift shop, December 2009 to December 2011. Many customers are wholesalers.
- Download: https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip (46 MB), saved as `data/raw/online_retail/online_retail_ii.zip`
- Cleaning: cancellations, postage and fee lines, and lines without a customer number are dropped. The two sheets overlap by nine days, and those orders count once.
- Use: real order values, purchase histories, and arrival order in the offer simulator. The data has no offers.
- Used here: all orders. The first year only builds up purchase histories, and the second year is served.

## Synthetic environments

The project generators are the default source for regret, drift, delay, and budget experiments.
