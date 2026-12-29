# LLM pilot summary (Qwen/Qwen2.5-7B-Instruct, 4-bit)

- 45 groups (5 per type x size), 180 answers, greedy decoding, k=10.
- Valid answers, anon: 100%
- Valid answers, anon_rows: 100%
- Valid answers, titles: 100%
- Valid answers, titles_rows: 100%
- Mean seconds per answer: 6.4
- Coupled metrics: included

## Overall means

                 nDCG_mean  nDCG_min  nDCG_minmax  AR_mean  AR_min  zRecall  P_mean  cnDCG_mean  cnDCG_min  member_hit
strategy                                                                                                              
Random               0.702     0.602        0.768    0.605   0.504    0.008   0.042       0.105      0.014       0.281
FirstK               0.851     0.786        0.871    0.701   0.627    0.000   0.052       0.125      0.032       0.353
AVG                  0.926     0.859        0.890    0.763   0.666    0.000   0.054       0.123      0.033       0.336
LMS                  0.912     0.862        0.909    0.749   0.679    0.000   0.046       0.112      0.029       0.317
EP-FuzzDA            0.923     0.870        0.910    0.759   0.688    0.000   0.050       0.118      0.032       0.344
LLM-anon             0.720     0.624        0.774    0.603   0.502    0.094   0.036       0.086      0.017       0.253
LLM-titles           0.773     0.677        0.792    0.643   0.546    0.006   0.051       0.131      0.036       0.328
LLM-anon_rows        0.849     0.761        0.838    0.697   0.597    0.011   0.054       0.139      0.037       0.344
LLM-titles_rows      0.856     0.767        0.837    0.698   0.596    0.000   0.054       0.133      0.036       0.344

## Layout test (rows minus table)

  version       metric   table    rows  mean_diff  rows_better_share  wilcoxon_p
0    anon    nDCG_mean  0.7196  0.8492     0.1296             0.8222      0.0000
1    anon     nDCG_min  0.6243  0.7605     0.1362             0.7556      0.0000
2    anon  nDCG_minmax  0.7741  0.8378     0.0637             0.6667      0.0053
3  titles    nDCG_mean  0.7731  0.8565     0.0834             0.8889      0.0000
4  titles     nDCG_min  0.6769  0.7666     0.0898             0.8444      0.0000
5  titles  nDCG_minmax  0.7920  0.8369     0.0449             0.6444      0.0120

## Similarity to the rules

                  jaccard_Random  jaccard_AVG  jaccard_LMS  jaccard_EP-FuzzDA  jaccard_FirstK  closest_AVG  closest_EP-FuzzDA  closest_LMS  closest_tie
condition   size                                                                                                                                       
anon        2              0.184        0.333        0.284              0.340           0.347        0.133              0.067        0.000        0.800
            4              0.173        0.223        0.221              0.207           0.227        0.067              0.067        0.333        0.533
            8              0.218        0.162        0.184              0.148           0.080        0.200              0.067        0.333        0.400
anon_rows   2              0.250        0.474        0.449              0.451           0.381        0.067              0.000        0.267        0.667
            4              0.237        0.415        0.437              0.430           0.246        0.000              0.067        0.267        0.667
            8              0.177        0.457        0.445              0.407           0.239        0.400              0.000        0.267        0.333
titles      2              0.236        0.268        0.266              0.272           0.325        0.000              0.133        0.133        0.733
            4              0.191        0.264        0.260              0.257           0.242        0.133              0.000        0.067        0.800
            8              0.200        0.280        0.267              0.273           0.217        0.133              0.067        0.267        0.533
titles_rows 2              0.186        0.384        0.376              0.371           0.370        0.133              0.067        0.267        0.533
            4              0.206        0.401        0.411              0.382           0.271        0.133              0.067        0.133        0.667
            8              0.199        0.474        0.408              0.426           0.287        0.400              0.000        0.200        0.400