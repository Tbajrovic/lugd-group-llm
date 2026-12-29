# LLM main run summary (Qwen/Qwen2.5-7B-Instruct, 4-bit)

- 450 groups (50 per type x size), 900 answers, greedy decoding, k=10.
- Valid answers, anon_rows: 100%
- Valid answers, titles_rows: 100%
- Mean seconds per answer: 6.6
- Coupled metrics: included

## Overall means

                 nDCG_mean  nDCG_min  nDCG_minmax  AR_mean  AR_min  zRecall  P_mean  cnDCG_mean  cnDCG_min  member_hit
strategy                                                                                                              
Random               0.698     0.600        0.770    0.608   0.507    0.002   0.036       0.093      0.010       0.258
FirstK               0.842     0.775        0.862    0.702   0.620    0.000   0.045       0.109      0.013       0.309
AVG                  0.923     0.850        0.882    0.765   0.668    0.001   0.048       0.111      0.014       0.315
LMS                  0.907     0.855        0.901    0.752   0.680    0.001   0.046       0.109      0.010       0.301
EP-FuzzDA            0.918     0.859        0.896    0.760   0.690    0.000   0.047       0.111      0.015       0.315
LLM-anon_rows        0.835     0.742        0.824    0.693   0.587    0.006   0.042       0.104      0.014       0.288
LLM-titles_rows      0.850     0.757        0.829    0.703   0.596    0.000   0.047       0.116      0.014       0.306

## Paired tests, all sizes

   size       metric                A              B  groups  mean_A  mean_B  mean_diff  A_better_share             p        p_holm
0   all    nDCG_mean    LLM-anon_rows         Random     450  0.8351  0.6978     0.1374           0.956  2.818868e-73  3.410830e-71
1   all    nDCG_mean    LLM-anon_rows         FirstK     450  0.8351  0.8422    -0.0071           0.473  1.383672e-01  1.000000e+00
2   all    nDCG_mean    LLM-anon_rows            AVG     450  0.8351  0.9225    -0.0874           0.000  1.852476e-75  2.445269e-73
3   all    nDCG_mean    LLM-anon_rows            LMS     450  0.8351  0.9072    -0.0721           0.031  6.784628e-74  8.345093e-72
4   all    nDCG_mean    LLM-anon_rows      EP-FuzzDA     450  0.8351  0.9185    -0.0833           0.009  2.131339e-75  2.770741e-73
5   all    nDCG_mean  LLM-titles_rows         Random     450  0.8498  0.6978     0.1521           0.984  3.445577e-75  4.410339e-73
6   all    nDCG_mean  LLM-titles_rows         FirstK     450  0.8498  0.8422     0.0077           0.564  5.396861e-03  8.095291e-02
7   all    nDCG_mean  LLM-titles_rows            AVG     450  0.8498  0.9225    -0.0727           0.000  1.852476e-75  2.445269e-73
8   all    nDCG_mean  LLM-titles_rows            LMS     450  0.8498  0.9072    -0.0574           0.064  3.293416e-72  3.919165e-70
9   all    nDCG_mean  LLM-titles_rows      EP-FuzzDA     450  0.8498  0.9185    -0.0686           0.009  2.656451e-75  3.426822e-73
10  all    nDCG_mean  LLM-titles_rows  LLM-anon_rows     450  0.8498  0.8351     0.0147           0.622  1.551731e-09  5.586232e-08
11  all     nDCG_min    LLM-anon_rows         Random     450  0.7421  0.5999     0.1422           0.889  2.779552e-62  3.252076e-60
12  all     nDCG_min    LLM-anon_rows         FirstK     450  0.7421  0.7745    -0.0325           0.358  1.522769e-10  6.243355e-09
13  all     nDCG_min    LLM-anon_rows            AVG     450  0.7421  0.8505    -0.1084           0.033  1.801492e-73  2.197821e-71
14  all     nDCG_min    LLM-anon_rows            LMS     450  0.7421  0.8546    -0.1125           0.024  1.384012e-74  1.730015e-72
15  all     nDCG_min    LLM-anon_rows      EP-FuzzDA     450  0.7421  0.8590    -0.1169           0.024  1.068176e-74  1.345902e-72
16  all     nDCG_min  LLM-titles_rows         Random     450  0.7572  0.5999     0.1573           0.936  1.516465e-69  1.789428e-67
17  all     nDCG_min  LLM-titles_rows         FirstK     450  0.7572  0.7745    -0.0173           0.451  2.699478e-04  5.129008e-03
18  all     nDCG_min  LLM-titles_rows            AVG     450  0.7572  0.8505    -0.0932           0.042  1.126536e-72  1.351843e-70
19  all     nDCG_min  LLM-titles_rows            LMS     450  0.7572  0.8546    -0.0974           0.036  2.686573e-74  3.331350e-72
20  all     nDCG_min  LLM-titles_rows      EP-FuzzDA     450  0.7572  0.8590    -0.1017           0.022  6.316836e-75  8.022382e-73
21  all     nDCG_min  LLM-titles_rows  LLM-anon_rows     450  0.7572  0.7421     0.0151           0.553  2.394559e-04  5.028574e-03
22  all  nDCG_minmax    LLM-anon_rows         Random     450  0.8236  0.7700     0.0536           0.696  1.261464e-18  7.064196e-17
23  all  nDCG_minmax    LLM-anon_rows         FirstK     450  0.8236  0.8617    -0.0381           0.338  1.341487e-13  6.036693e-12
24  all  nDCG_minmax    LLM-anon_rows            AVG     450  0.8236  0.8824    -0.0588           0.222  6.676235e-38  7.477383e-36
25  all  nDCG_minmax    LLM-anon_rows            LMS     450  0.8236  0.9007    -0.0771           0.191  2.733263e-50  3.143252e-48
26  all  nDCG_minmax    LLM-anon_rows      EP-FuzzDA     450  0.8236  0.8963    -0.0727           0.200  1.239900e-47  1.401087e-45
27  all  nDCG_minmax  LLM-titles_rows         Random     450  0.8290  0.7700     0.0590           0.673  1.587587e-20  9.525523e-19
28  all  nDCG_minmax  LLM-titles_rows         FirstK     450  0.8290  0.8617    -0.0327           0.358  7.129247e-11  2.994284e-09
29  all  nDCG_minmax  LLM-titles_rows            AVG     450  0.8290  0.8824    -0.0534           0.233  2.439946e-35  2.708340e-33
30  all  nDCG_minmax  LLM-titles_rows            LMS     450  0.8290  0.9007    -0.0717           0.173  8.034788e-51  9.320354e-49
31  all  nDCG_minmax  LLM-titles_rows      EP-FuzzDA     450  0.8290  0.8963    -0.0673           0.187  2.948970e-50  3.361826e-48
32  all  nDCG_minmax  LLM-titles_rows  LLM-anon_rows     450  0.8290  0.8236     0.0054           0.500  4.508091e-01  1.000000e+00

## Similarity to the rules

                  jaccard_Random  jaccard_AVG  jaccard_LMS  jaccard_EP-FuzzDA  jaccard_FirstK  closest_AVG  closest_EP-FuzzDA  closest_LMS  closest_tie
condition   size                                                                                                                                       
anon_rows   2              0.212        0.423        0.408              0.407           0.327        0.200              0.100        0.220        0.480
            4              0.216        0.411        0.405              0.394           0.229        0.167              0.047        0.227        0.560
            8              0.209        0.411        0.397              0.390           0.212        0.193              0.047        0.193        0.567
titles_rows 2              0.213        0.423        0.404              0.412           0.347        0.160              0.080        0.127        0.633
            4              0.213        0.435        0.418              0.421           0.272        0.147              0.073        0.140        0.640
            8              0.223        0.447        0.417              0.430           0.287        0.180              0.053        0.173        0.593