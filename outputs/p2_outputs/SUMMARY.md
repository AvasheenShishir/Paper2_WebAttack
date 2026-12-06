# Paper 2 results (2026-12-06 23:13)

Device: mps  Seeds: [42]

## Dataset
```
{
 "removed_conflicting_label": 1897,
 "removed_exact_duplicates": 39980,
 "final_class_counts": {
  "Benign": 15000,
  "SQLi": 15000,
  "XSS": 10657,
  "CMDi": 9058,
  "PathTraversal": 15000,
  "OtherInjection": 703
 },
 "final_source_counts": {
  "PayloadsAllTheThings": 18017,
  "SecLists": 17439,
  "HttpParamsDataset": 16032,
  "KaggleSQLi": 12232,
  "SQLiSentences": 1364,
  "fuzzdb": 334
 },
 "n_template_groups": 47811,
 "cap_per_class": 15000,
 "group_overlap_train_test": 0,
 "split_counts": {
  "Benign": {
   "test": 3000,
   "train": 10500,
   "val": 1500
  },
  "CMDi": {
   "test": 1812,
   "train": 6340,
   "val": 906
  },
  "OtherInjection": {
   "test": 141,
   "train": 492,
   "val": 70
  },
  "PathTraversal": {
   "test": 3000,
   "train": 10500,
   "val": 1500
  },
  "SQLi": {
   "test": 3000,
   "train": 10500,
   "val": 1500
  },
  "XSS": {
   "test": 2131,
   "train": 7461,
   "val": 1065
  }
 },
 "near_dup": {
  "n_sampled": 3000,
  "frac_ge_0.90": 0.2683333333333333,
  "frac_ge_0.95": 0.19466666666666665,
  "median_nearest_sim": 0.7857922364692969,
  "per_class_frac_ge_0.90": {
   "Benign": 0.0,
   "CMDi": 0.02619047619047619,
   "OtherInjection": 0.07692307692307693,
   "PathTraversal": 0.7751479289940828,
   "SQLi": 0.29285714285714287,
   "XSS": 0.12550607287449392
  }
 },
 "loso": {
  "held_out_source": "HttpParamsDataset",
  "test_size": 16032,
  "test_class_counts": {
   "Benign": 8323,
   "SQLi": 6939,
   "XSS": 531,
   "PathTraversal": 150,
   "CMDi": 89
  },
  "train_size": 33288,
  "val_size": 4588,
  "purged_near_duplicates": 523,
  "train_class_counts": {
   "PathTraversal": 9827,
   "XSS": 6865,
   "CMDi": 6224,
   "Benign": 5341,
   "SQLi": 4539,
   "OtherInjection": 492
  }
 },
 "bert_truncation_rate": 0.020132073741172155
}
```
## Main results (test set)
```
                    Model  n_seeds Accuracy Macro-P Macro-R Macro-F1 Weighted-F1  MCC  AUC   FPR    DR
              TF-IDF + NB        1    84.39   88.04   84.82    83.89       83.03 0.82 0.99 60.90 99.10
              TF-IDF + LR        1    99.12   97.56   97.34    97.45       99.12 0.99 1.00  0.07 99.54
             TF-IDF + SVM        1    99.18   98.11   97.07    97.57       99.18 0.99 1.00  0.03 99.54
              TF-IDF + RF        1    98.65   98.49   95.12    96.61       98.64 0.98 1.00  0.07 98.86
                 Char-CNN        1    99.24   97.62   97.35    97.48       99.23 0.99 1.00  0.10 99.71
              Char-BiLSTM        1    98.67   95.75   95.88    95.81       98.67 0.98 1.00  0.10 99.46
         Frozen BERT + LR        1    98.43   94.36   95.15    94.74       98.43 0.98 1.00  0.53 99.52
DistilBERT (single-stage)        1    99.20   98.33   96.32    97.25       99.19 0.99 1.00  0.23 99.82
      BERT (single-stage)        1    99.26   97.88   96.82    97.33       99.25 0.99 1.00  0.10 99.81
Two-stage BERT (proposed)        1    99.25   97.69   96.62    97.13       99.25 0.99 1.00  0.10 99.87
```

## LOSO
```
                    Model  Accuracy  Macro-F1      FPR      DR  F1-Benign  F1-SQLi   F1-XSS  F1-CMDi  F1-PathTraversal
             TF-IDF + SVM  0.619823  0.564881 0.729424 1.00000   0.425910 0.837720 0.249580 0.590038          0.721154
                 Char-CNN  0.618326  0.464126 0.730145 1.00000   0.425017 0.910309 0.240480 0.537879          0.206946
Two-stage BERT (proposed)  0.669099  0.459264 0.633906 0.99987   0.535925 0.982578 0.211448 0.180268          0.386100
```
