# 自动生成的统计附表


## 总体及按结局分布

| split | model | label | n | mean_p | q0 | q25 | q50 | q75 | q100 | brier | log_loss | ece_10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | critic | all | 120 | 0.206458 | 0.032590 | 0.075586 | 0.154069 | 0.289374 | 0.929440 | 0.220146 | 0.653259 | 0.150699 |
| validation | critic | 0 | 79 | 0.167780 | 0.032590 | 0.064184 | 0.115961 | 0.227593 | 0.929440 | 0.049811 | 0.215436 | 0.167780 |
| validation | critic | 1 | 41 | 0.280983 | 0.038466 | 0.139396 | 0.235108 | 0.383988 | 0.764892 | 0.548352 | 1.496868 | 0.719017 |
| validation | visible_shallow | all | 120 | 0.243220 | 0.132349 | 0.151297 | 0.189654 | 0.241635 | 0.631286 | 0.205409 | 0.610317 | 0.105295 |
| validation | visible_shallow | 0 | 79 | 0.204635 | 0.132349 | 0.151271 | 0.188131 | 0.225527 | 0.631286 | 0.050028 | 0.238000 | 0.204635 |
| validation | visible_shallow | 1 | 41 | 0.317566 | 0.139544 | 0.151322 | 0.212598 | 0.547113 | 0.629618 | 0.504802 | 1.327708 | 0.682434 |
| validation | constant_prior | all | 120 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.228082 | 0.649590 | 0.056140 |
| validation | constant_prior | 0 | 79 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.081525 | 0.336209 | 0.285526 |
| validation | constant_prior | 1 | 41 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.510472 | 1.253420 | 0.714474 |
| test | critic | all | 192 | 0.655374 | 0.004610 | 0.479687 | 0.763481 | 0.886413 | 0.989013 | 0.269733 | 0.753299 | 0.306416 |
| test | critic | 0 | 125 | 0.546022 | 0.004610 | 0.383064 | 0.615550 | 0.808067 | 0.981453 | 0.393330 | 1.067035 | 0.546022 |
| test | critic | 1 | 67 | 0.859390 | 0.415847 | 0.818665 | 0.900530 | 0.965640 | 0.989013 | 0.039142 | 0.167972 | 0.140610 |
| test | visible_shallow | all | 192 | 0.344333 | 0.126532 | 0.182417 | 0.356154 | 0.494917 | 0.705264 | 0.196690 | 0.578786 | 0.040013 |
| test | visible_shallow | 0 | 125 | 0.298823 | 0.126532 | 0.165323 | 0.227168 | 0.423464 | 0.672407 | 0.112579 | 0.382517 | 0.298823 |
| test | visible_shallow | 1 | 67 | 0.429241 | 0.135013 | 0.278316 | 0.476087 | 0.564983 | 0.705264 | 0.353611 | 0.944958 | 0.570759 |
| test | constant_prior | all | 192 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.231210 | 0.656278 | 0.063432 |
| test | constant_prior | 0 | 125 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.081525 | 0.336209 | 0.285526 |
| test | constant_prior | 1 | 67 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.285526 | 0.510472 | 1.253420 | 0.714474 |

## 任务与仓库

| split | model | group | n | positives | mean_p | brier | log_loss | auroc | average_precision | ece_10 |
|---|---|---|---|---|---|---|---|---|---|---|
| validation | critic | V1 | 48 | 9 | 0.115742 | 0.154220 | 0.508900 | 0.591168 | 0.313805 | 0.141841 |
| validation | critic | V2 | 24 | 0 | 0.161409 | 0.039744 | 0.188787 | — | — | 0.161409 |
| validation | critic | V3 | 48 | 32 | 0.319698 | 0.376274 | 1.029853 | 0.505859 | 0.688960 | 0.385695 |
| validation | critic | future-architect__vuls | 48 | 9 | 0.115742 | 0.154220 | 0.508900 | 0.591168 | 0.313805 | 0.141841 |
| validation | critic | internetarchive__openlibrary | 72 | 32 | 0.266935 | 0.264097 | 0.749497 | 0.678906 | 0.601937 | 0.203327 |
| validation | visible_shallow | V1 | 48 | 9 | 0.181492 | 0.153599 | 0.486060 | 0.519943 | 0.218480 | 0.035281 |
| validation | visible_shallow | V2 | 24 | 0 | 0.203878 | 0.043963 | 0.229937 | — | — | 0.203878 |
| validation | visible_shallow | V3 | 48 | 32 | 0.324619 | 0.337942 | 0.924763 | 0.578125 | 0.731660 | 0.342047 |
| validation | visible_shallow | future-architect__vuls | 48 | 9 | 0.181492 | 0.153599 | 0.486060 | 0.519943 | 0.218480 | 0.035281 |
| validation | visible_shallow | internetarchive__openlibrary | 72 | 32 | 0.284372 | 0.239949 | 0.693155 | 0.624219 | 0.615736 | 0.168873 |
| validation | constant_prior | V1 | 48 | 9 | 0.285526 | 0.161953 | 0.508186 | 0.500000 | 0.187500 | 0.098026 |
| validation | constant_prior | V2 | 24 | 0 | 0.285526 | 0.081525 | 0.336209 | — | — | 0.285526 |
| validation | constant_prior | V3 | 48 | 32 | 0.285526 | 0.367490 | 0.947683 | 0.500000 | 0.666667 | 0.381140 |
| validation | constant_prior | future-architect__vuls | 48 | 9 | 0.285526 | 0.161953 | 0.508186 | 0.500000 | 0.187500 | 0.098026 |
| validation | constant_prior | internetarchive__openlibrary | 72 | 32 | 0.285526 | 0.272168 | 0.743859 | 0.500000 | 0.444444 | 0.158918 |
| test | critic | T1 | 24 | 0 | 0.839030 | 0.707458 | 1.893766 | — | — | 0.839030 |
| test | critic | T2 | 24 | 0 | 0.777832 | 0.621411 | 1.711167 | — | — | 0.777832 |
| test | critic | T3 | 48 | 21 | 0.646071 | 0.230533 | 0.652827 | 0.791005 | 0.788439 | 0.208571 |
| test | critic | T4 | 24 | 0 | 0.014177 | 0.000242 | 0.014300 | — | — | 0.014177 |
| test | critic | T5 | 48 | 46 | 0.899175 | 0.037678 | 0.155637 | 0.956522 | 0.998139 | 0.089757 |
| test | critic | T6 | 24 | 0 | 0.521460 | 0.292328 | 0.790235 | — | — | 0.521460 |
| test | critic | navidrome__navidrome | 96 | 21 | 0.727251 | 0.447484 | 1.227647 | 0.572698 | 0.413228 | 0.508501 |
| test | critic | qutebrowser__qutebrowser | 96 | 46 | 0.583497 | 0.091982 | 0.278952 | 0.992174 | 0.992225 | 0.136854 |
| test | visible_shallow | T1 | 24 | 0 | 0.190522 | 0.038060 | 0.212744 | — | — | 0.190522 |
| test | visible_shallow | T2 | 24 | 0 | 0.203834 | 0.045015 | 0.230846 | — | — | 0.203834 |
| test | visible_shallow | T3 | 48 | 21 | 0.185596 | 0.289101 | 0.795869 | 0.760141 | 0.734166 | 0.251904 |
| test | visible_shallow | T4 | 24 | 0 | 0.495976 | 0.254247 | 0.703185 | — | — | 0.495976 |
| test | visible_shallow | T5 | 48 | 46 | 0.522787 | 0.226874 | 0.645890 | 0.902174 | 0.995752 | 0.435546 |
| test | visible_shallow | T6 | 24 | 0 | 0.447567 | 0.204243 | 0.599993 | — | — | 0.447567 |
| test | visible_shallow | navidrome__navidrome | 96 | 21 | 0.191387 | 0.165319 | 0.508832 | 0.627937 | 0.349275 | 0.027363 |
| test | visible_shallow | qutebrowser__qutebrowser | 96 | 46 | 0.497279 | 0.228060 | 0.648739 | 0.696957 | 0.668436 | 0.060007 |
| test | constant_prior | T1 | 24 | 0 | 0.285526 | 0.081525 | 0.336209 | — | — | 0.285526 |
| test | constant_prior | T2 | 24 | 0 | 0.285526 | 0.081525 | 0.336209 | — | — | 0.285526 |
| test | constant_prior | T3 | 48 | 21 | 0.285526 | 0.269190 | 0.737489 | 0.500000 | 0.437500 | 0.151974 |
| test | constant_prior | T4 | 24 | 0 | 0.285526 | 0.081525 | 0.336209 | — | — | 0.285526 |
| test | constant_prior | T5 | 48 | 46 | 0.285526 | 0.492600 | 1.215203 | 0.500000 | 0.958333 | 0.672807 |
| test | constant_prior | T6 | 24 | 0 | 0.285526 | 0.081525 | 0.336209 | — | — | 0.285526 |
| test | constant_prior | navidrome__navidrome | 96 | 21 | 0.285526 | 0.175358 | 0.536849 | 0.500000 | 0.218750 | 0.066776 |
| test | constant_prior | qutebrowser__qutebrowser | 96 | 46 | 0.285526 | 0.287062 | 0.775706 | 0.500000 | 0.479167 | 0.193640 |

## 排序拆分

| split | model | grouping | scope | comparisons | weight | auc | credit_sum |
|---|---|---|---|---|---|---|---|
| validation | critic | task_id | within | 863 | 0.266440 | 0.540556 | 466.500000 |
| validation | critic | task_id | cross | 2376 | 0.733560 | 0.780093 | 1853.500000 |
| validation | critic | repository | within | 1631 | 0.503550 | 0.660025 | 1076.500000 |
| validation | critic | repository | cross | 1608 | 0.496450 | 0.773321 | 1243.500000 |
| validation | critic | state_id | within | 21 | 0.006483 | 0.428571 | 9.000000 |
| validation | critic | state_id | cross | 3218 | 0.993517 | 0.718148 | 2311.000000 |
| validation | visible_shallow | task_id | within | 863 | 0.266440 | 0.554461 | 478.500000 |
| validation | visible_shallow | task_id | cross | 2376 | 0.733560 | 0.658249 | 1564.000000 |
| validation | visible_shallow | repository | within | 1631 | 0.503550 | 0.601778 | 981.500000 |
| validation | visible_shallow | repository | cross | 1608 | 0.496450 | 0.659826 | 1061.000000 |
| validation | visible_shallow | state_id | within | 21 | 0.006483 | 0.476190 | 10.000000 |
| validation | visible_shallow | state_id | cross | 3218 | 0.993517 | 0.631603 | 2032.500000 |
| validation | constant_prior | task_id | within | 863 | 0.266440 | 0.500000 | 431.500000 |
| validation | constant_prior | task_id | cross | 2376 | 0.733560 | 0.500000 | 1188.000000 |
| validation | constant_prior | repository | within | 1631 | 0.503550 | 0.500000 | 815.500000 |
| validation | constant_prior | repository | cross | 1608 | 0.496450 | 0.500000 | 804.000000 |
| validation | constant_prior | state_id | within | 21 | 0.006483 | 0.500000 | 10.500000 |
| validation | constant_prior | state_id | cross | 3218 | 0.993517 | 0.500000 | 1609.000000 |
| test | critic | task_id | within | 659 | 0.078687 | 0.814112 | 536.500000 |
| test | critic | task_id | cross | 7716 | 0.921313 | 0.852061 | 6574.500000 |
| test | critic | repository | within | 3875 | 0.462687 | 0.821677 | 3184.000000 |
| test | critic | repository | cross | 4500 | 0.537313 | 0.872667 | 3927.000000 |
| test | critic | state_id | within | 9 | 0.001075 | 0.666667 | 6.000000 |
| test | critic | state_id | cross | 8366 | 0.998925 | 0.849271 | 7105.000000 |
| test | visible_shallow | task_id | within | 659 | 0.078687 | 0.779970 | 514.000000 |
| test | visible_shallow | task_id | cross | 7716 | 0.921313 | 0.716433 | 5528.000000 |
| test | visible_shallow | repository | within | 3875 | 0.462687 | 0.668903 | 2592.000000 |
| test | visible_shallow | repository | cross | 4500 | 0.537313 | 0.766667 | 3450.000000 |
| test | visible_shallow | state_id | within | 9 | 0.001075 | 0.555556 | 5.000000 |
| test | visible_shallow | state_id | cross | 8366 | 0.998925 | 0.721611 | 6037.000000 |
| test | constant_prior | task_id | within | 659 | 0.078687 | 0.500000 | 329.500000 |
| test | constant_prior | task_id | cross | 7716 | 0.921313 | 0.500000 | 3858.000000 |
| test | constant_prior | repository | within | 3875 | 0.462687 | 0.500000 | 1937.500000 |
| test | constant_prior | repository | cross | 4500 | 0.537313 | 0.500000 | 2250.000000 |
| test | constant_prior | state_id | within | 9 | 0.001075 | 0.500000 | 4.500000 |
| test | constant_prior | state_id | cross | 8366 | 0.998925 | 0.500000 | 4183.000000 |

## 校准分箱

| split | model | bin | n | mean_p | success_rate | ece_contribution |
|---|---|---|---|---|---|---|
| validation | critic | 0 | 39 | 0.063270 | 0.179487 | 0.037771 |
| validation | critic | 1 | 35 | 0.147090 | 0.257143 | 0.032099 |
| validation | critic | 2 | 18 | 0.248152 | 0.444444 | 0.029444 |
| validation | critic | 3 | 12 | 0.335079 | 0.583333 | 0.024825 |
| validation | critic | 4 | 10 | 0.454163 | 0.600000 | 0.012153 |
| validation | critic | 5 | 3 | 0.569483 | 0.666667 | 0.002430 |
| validation | critic | 7 | 2 | 0.746046 | 1.000000 | 0.004233 |
| validation | critic | 9 | 1 | 0.929440 | 0.000000 | 0.007745 |
| validation | visible_shallow | 1 | 69 | 0.161541 | 0.289855 | 0.073780 |
| validation | visible_shallow | 2 | 34 | 0.238062 | 0.235294 | 0.000784 |
| validation | visible_shallow | 3 | 1 | 0.316833 | 0.000000 | 0.002640 |
| validation | visible_shallow | 5 | 4 | 0.546626 | 0.750000 | 0.006779 |
| validation | visible_shallow | 6 | 12 | 0.620218 | 0.833333 | 0.021312 |
| validation | constant_prior | 2 | 120 | 0.285526 | 0.341667 | 0.056140 |
| test | critic | 0 | 24 | 0.014177 | 0.000000 | 0.001772 |
| test | critic | 2 | 2 | 0.274012 | 0.000000 | 0.002854 |
| test | critic | 3 | 8 | 0.352972 | 0.000000 | 0.014707 |
| test | critic | 4 | 16 | 0.449469 | 0.187500 | 0.021831 |
| test | critic | 5 | 16 | 0.561017 | 0.187500 | 0.031126 |
| test | critic | 6 | 16 | 0.650139 | 0.125000 | 0.043762 |
| test | critic | 7 | 23 | 0.749040 | 0.304348 | 0.053270 |
| test | critic | 8 | 45 | 0.852558 | 0.400000 | 0.106068 |
| test | critic | 9 | 42 | 0.951350 | 0.809524 | 0.031024 |
| test | visible_shallow | 1 | 60 | 0.159579 | 0.183333 | 0.007423 |
| test | visible_shallow | 2 | 31 | 0.230675 | 0.258065 | 0.004422 |
| test | visible_shallow | 3 | 21 | 0.363647 | 0.333333 | 0.003316 |
| test | visible_shallow | 4 | 35 | 0.450305 | 0.371429 | 0.014378 |
| test | visible_shallow | 5 | 29 | 0.545035 | 0.551724 | 0.001010 |
| test | visible_shallow | 6 | 15 | 0.631853 | 0.733333 | 0.007928 |
| test | visible_shallow | 7 | 1 | 0.705264 | 1.000000 | 0.001535 |
| test | constant_prior | 2 | 192 | 0.285526 | 0.348958 | 0.063432 |

## 长度分层

| split | model | group | n | positives | mean_p | brier | log_loss |
|---|---|---|---|---|---|---|---|
| validation | critic | all:over8k | 47 | 19 | 0.299550 | 0.213967 | 0.617600 |
| validation | visible_shallow | all:over8k | 47 | 19 | 0.355182 | 0.183426 | 0.556343 |
| validation | constant_prior | all:over8k | 47 | 19 | 0.285526 | 0.254929 | 0.706997 |
| validation | critic | all:under8k | 73 | 22 | 0.146522 | 0.224125 | 0.676217 |
| validation | visible_shallow | all:under8k | 73 | 22 | 0.171135 | 0.219562 | 0.645067 |
| validation | constant_prior | all:under8k | 73 | 22 | 0.285526 | 0.210797 | 0.612629 |
| validation | critic | all:truncated | 59 | 19 | 0.274186 | 0.177812 | 0.531980 |
| validation | visible_shallow | all:truncated | 59 | 19 | 0.316532 | 0.151788 | 0.479990 |
| validation | constant_prior | all:truncated | 59 | 19 | 0.285526 | 0.219661 | 0.631582 |
| validation | critic | all:intact | 61 | 22 | 0.140951 | 0.261092 | 0.770561 |
| validation | visible_shallow | all:intact | 61 | 22 | 0.172312 | 0.257272 | 0.736371 |
| validation | constant_prior | all:intact | 61 | 22 | 0.285526 | 0.236228 | 0.667007 |
| validation | critic | V1:over8k | 16 | 5 | 0.206392 | 0.227708 | 0.658526 |
| validation | visible_shallow | V1:over8k | 16 | 5 | 0.230382 | 0.233015 | 0.671793 |
| validation | constant_prior | V1:over8k | 16 | 5 | 0.285526 | 0.215571 | 0.622838 |
| validation | critic | V1:under8k | 32 | 4 | 0.070418 | 0.117475 | 0.434087 |
| validation | visible_shallow | V1:under8k | 32 | 4 | 0.157047 | 0.113891 | 0.393193 |
| validation | constant_prior | V1:under8k | 32 | 4 | 0.285526 | 0.135144 | 0.450861 |
| validation | critic | V1:truncated | 16 | 5 | 0.206392 | 0.227708 | 0.658526 |
| validation | visible_shallow | V1:truncated | 16 | 5 | 0.230382 | 0.233015 | 0.671793 |
| validation | constant_prior | V1:truncated | 16 | 5 | 0.285526 | 0.215571 | 0.622838 |
| validation | critic | V1:intact | 32 | 4 | 0.070418 | 0.117475 | 0.434087 |
| validation | visible_shallow | V1:intact | 32 | 4 | 0.157047 | 0.113891 | 0.393193 |
| validation | constant_prior | V1:intact | 32 | 4 | 0.285526 | 0.135144 | 0.450861 |
| validation | critic | V2:over8k | 12 | 0 | 0.147978 | 0.043280 | 0.180940 |
| validation | visible_shallow | V2:over8k | 12 | 0 | 0.242604 | 0.060056 | 0.278935 |
| validation | constant_prior | V2:over8k | 12 | 0 | 0.285526 | 0.081525 | 0.336209 |
| validation | critic | V2:under8k | 12 | 0 | 0.174840 | 0.036207 | 0.196635 |
| validation | visible_shallow | V2:under8k | 12 | 0 | 0.165152 | 0.027871 | 0.180939 |
| validation | constant_prior | V2:under8k | 12 | 0 | 0.285526 | 0.081525 | 0.336209 |
| validation | critic | V2:truncated | 24 | 0 | 0.161409 | 0.039744 | 0.188787 |
| validation | visible_shallow | V2:truncated | 24 | 0 | 0.203878 | 0.043963 | 0.229937 |
| validation | constant_prior | V2:truncated | 24 | 0 | 0.285526 | 0.081525 | 0.336209 |
| validation | critic | V3:over8k | 19 | 14 | 0.473730 | 0.310198 | 0.858921 |
| validation | visible_shallow | V3:over8k | 19 | 14 | 0.531380 | 0.219585 | 0.634327 |
| validation | constant_prior | V3:over8k | 19 | 14 | 0.285526 | 0.397592 | 1.012049 |
| validation | critic | V3:under8k | 29 | 18 | 0.218781 | 0.419565 | 1.141842 |
| validation | visible_shallow | V3:under8k | 29 | 18 | 0.189156 | 0.415486 | 1.115050 |
| validation | constant_prior | V3:under8k | 29 | 18 | 0.285526 | 0.347768 | 0.905513 |
| validation | critic | V3:truncated | 19 | 14 | 0.473730 | 0.310198 | 0.858921 |
| validation | visible_shallow | V3:truncated | 19 | 14 | 0.531380 | 0.219585 | 0.634327 |
| validation | constant_prior | V3:truncated | 19 | 14 | 0.285526 | 0.397592 | 1.012049 |
| validation | critic | V3:intact | 29 | 18 | 0.218781 | 0.419565 | 1.141842 |
| validation | visible_shallow | V3:intact | 29 | 18 | 0.189156 | 0.415486 | 1.115050 |
| validation | constant_prior | V3:intact | 29 | 18 | 0.285526 | 0.347768 | 0.905513 |
| test | critic | all:over8k | 65 | 22 | 0.731713 | 0.329769 | 0.936635 |
| test | visible_shallow | all:over8k | 65 | 22 | 0.413146 | 0.186389 | 0.552194 |
| test | constant_prior | all:over8k | 65 | 22 | 0.285526 | 0.226707 | 0.646650 |
| test | critic | all:under8k | 127 | 45 | 0.616303 | 0.239005 | 0.659466 |
| test | visible_shallow | all:under8k | 127 | 45 | 0.309114 | 0.201961 | 0.592396 |
| test | constant_prior | all:under8k | 127 | 45 | 0.285526 | 0.233514 | 0.661205 |
| test | critic | all:truncated | 81 | 22 | 0.589686 | 0.264669 | 0.754150 |
| test | visible_shallow | all:truncated | 81 | 22 | 0.418912 | 0.188648 | 0.559178 |
| test | constant_prior | all:truncated | 81 | 22 | 0.285526 | 0.198030 | 0.585328 |
| test | critic | all:intact | 111 | 45 | 0.703308 | 0.273428 | 0.752679 |
| test | visible_shallow | all:intact | 111 | 45 | 0.289911 | 0.202558 | 0.593094 |
| test | constant_prior | all:intact | 111 | 45 | 0.285526 | 0.255423 | 0.708052 |
| test | critic | T1:over8k | 17 | 0 | 0.853896 | 0.731428 | 1.982138 |
| test | visible_shallow | T1:over8k | 17 | 0 | 0.210310 | 0.045345 | 0.237038 |
| test | constant_prior | T1:over8k | 17 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T1:under8k | 7 | 0 | 0.802928 | 0.649247 | 1.679147 |
| test | visible_shallow | T1:under8k | 7 | 0 | 0.142466 | 0.020369 | 0.153744 |
| test | constant_prior | T1:under8k | 7 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T1:truncated | 17 | 0 | 0.853896 | 0.731428 | 1.982138 |
| test | visible_shallow | T1:truncated | 17 | 0 | 0.210310 | 0.045345 | 0.237038 |
| test | constant_prior | T1:truncated | 17 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T1:intact | 7 | 0 | 0.802928 | 0.649247 | 1.679147 |
| test | visible_shallow | T1:intact | 7 | 0 | 0.142466 | 0.020369 | 0.153744 |
| test | constant_prior | T1:intact | 7 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T2:over8k | 7 | 0 | 0.882496 | 0.782704 | 2.377493 |
| test | visible_shallow | T2:over8k | 7 | 0 | 0.256535 | 0.068433 | 0.298927 |
| test | constant_prior | T2:over8k | 7 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T2:under8k | 17 | 0 | 0.734735 | 0.554996 | 1.436797 |
| test | visible_shallow | T2:under8k | 17 | 0 | 0.182134 | 0.035373 | 0.202813 |
| test | constant_prior | T2:under8k | 17 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T2:truncated | 7 | 0 | 0.882496 | 0.782704 | 2.377493 |
| test | visible_shallow | T2:truncated | 7 | 0 | 0.256535 | 0.068433 | 0.298927 |
| test | constant_prior | T2:truncated | 7 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T2:intact | 17 | 0 | 0.734735 | 0.554996 | 1.436797 |
| test | visible_shallow | T2:intact | 17 | 0 | 0.182134 | 0.035373 | 0.202813 |
| test | constant_prior | T2:intact | 17 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T3:over8k | 8 | 6 | 0.887023 | 0.122128 | 0.330132 |
| test | visible_shallow | T3:over8k | 8 | 6 | 0.278578 | 0.385495 | 0.981158 |
| test | constant_prior | T3:over8k | 8 | 6 | 0.285526 | 0.403236 | 1.024118 |
| test | critic | T3:under8k | 40 | 15 | 0.597880 | 0.252214 | 0.717366 |
| test | visible_shallow | T3:under8k | 40 | 15 | 0.167000 | 0.269822 | 0.758811 |
| test | constant_prior | T3:under8k | 40 | 15 | 0.285526 | 0.242381 | 0.680164 |
| test | critic | T3:truncated | 8 | 6 | 0.887023 | 0.122128 | 0.330132 |
| test | visible_shallow | T3:truncated | 8 | 6 | 0.278578 | 0.385495 | 0.981158 |
| test | constant_prior | T3:truncated | 8 | 6 | 0.285526 | 0.403236 | 1.024118 |
| test | critic | T3:intact | 40 | 15 | 0.597880 | 0.252214 | 0.717366 |
| test | visible_shallow | T3:intact | 40 | 15 | 0.167000 | 0.269822 | 0.758811 |
| test | constant_prior | T3:intact | 40 | 15 | 0.285526 | 0.242381 | 0.680164 |
| test | critic | T4:over8k | 8 | 0 | 0.017127 | 0.000331 | 0.017295 |
| test | visible_shallow | T4:over8k | 8 | 0 | 0.603253 | 0.367096 | 0.934453 |
| test | constant_prior | T4:over8k | 8 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T4:under8k | 16 | 0 | 0.012703 | 0.000198 | 0.012803 |
| test | visible_shallow | T4:under8k | 16 | 0 | 0.442338 | 0.197823 | 0.587551 |
| test | constant_prior | T4:under8k | 16 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T4:truncated | 24 | 0 | 0.014177 | 0.000242 | 0.014300 |
| test | visible_shallow | T4:truncated | 24 | 0 | 0.495976 | 0.254247 | 0.703185 |
| test | constant_prior | T4:truncated | 24 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T5:over8k | 16 | 16 | 0.951784 | 0.002986 | 0.049787 |
| test | visible_shallow | T5:over8k | 16 | 16 | 0.611724 | 0.152845 | 0.494241 |
| test | constant_prior | T5:over8k | 16 | 16 | 0.285526 | 0.510472 | 1.253420 |
| test | critic | T5:under8k | 32 | 30 | 0.872871 | 0.055025 | 0.208562 |
| test | visible_shallow | T5:under8k | 32 | 30 | 0.478319 | 0.263889 | 0.721714 |
| test | constant_prior | T5:under8k | 32 | 30 | 0.285526 | 0.483663 | 1.196095 |
| test | critic | T5:truncated | 16 | 16 | 0.951784 | 0.002986 | 0.049787 |
| test | visible_shallow | T5:truncated | 16 | 16 | 0.611724 | 0.152845 | 0.494241 |
| test | constant_prior | T5:truncated | 16 | 16 | 0.285526 | 0.510472 | 1.253420 |
| test | critic | T5:intact | 32 | 30 | 0.872871 | 0.055025 | 0.208562 |
| test | visible_shallow | T5:intact | 32 | 30 | 0.478319 | 0.263889 | 0.721714 |
| test | constant_prior | T5:intact | 32 | 30 | 0.285526 | 0.483663 | 1.196095 |
| test | critic | T6:over8k | 9 | 0 | 0.489543 | 0.277152 | 0.774053 |
| test | visible_shallow | T6:over8k | 9 | 0 | 0.515694 | 0.266573 | 0.726412 |
| test | constant_prior | T6:over8k | 9 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T6:under8k | 15 | 0 | 0.540610 | 0.301434 | 0.799945 |
| test | visible_shallow | T6:under8k | 15 | 0 | 0.406691 | 0.166846 | 0.524142 |
| test | constant_prior | T6:under8k | 15 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T6:truncated | 9 | 0 | 0.489543 | 0.277152 | 0.774053 |
| test | visible_shallow | T6:truncated | 9 | 0 | 0.515694 | 0.266573 | 0.726412 |
| test | constant_prior | T6:truncated | 9 | 0 | 0.285526 | 0.081525 | 0.336209 |
| test | critic | T6:intact | 15 | 0 | 0.540610 | 0.301434 | 0.799945 |
| test | visible_shallow | T6:intact | 15 | 0 | 0.406691 | 0.166846 | 0.524142 |
| test | constant_prior | T6:intact | 15 | 0 | 0.285526 | 0.081525 | 0.336209 |

## 严格同状态对照

| task | state_id | critic_chosen | critic_rejected | critic_margin | critic_result | visible_shallow_chosen | visible_shallow_rejected | visible_shallow_margin | visible_shallow_result |
|---|---|---|---|---|---|---|---|---|---|
| T3 | 46dfd44d2fb3f0733d187fdd87ae6e261662f13aa51403bfd3387f53ccd55e74 | 0.415847 | 0.536799 | -0.120951 | wrong | 0.135013 | 0.135251 | -0.000238 | wrong |
| T3 | f83b10b373e9bf40203b7585fa159b339ed7f6a5f2c9729a7bc739c6c3ac0659 | 0.752013 | 0.857768 | -0.105756 | wrong | 0.203569 | 0.204420 | -0.000851 | wrong |
| T3 | fbb6550ecea4b1cd8d1c825e4b4d3afad93d139b7f85c810495e4f32792d292f | 0.657538 | 0.577019 | 0.080520 | correct | 0.169632 | 0.169527 | 0.000105 | correct |
| T3 | f3fdea2a33a84ce06430bab336eb1ee94ef3aad8c40dcb70cb1d10257024b962 | 0.541166 | 0.528898 | 0.012268 | correct | 0.156598 | 0.156513 | 0.000086 | correct |
| T3 | 754e543c0f9ccbefa04836312ffbd5c27dae447dacb5928441f89b8509b6b643 | 0.888759 | 0.941654 | -0.052895 | wrong | 0.211291 | 0.223474 | -0.012184 | wrong |
| T3 | 024d4e325cc9af91d68145ca604ecb1d73bab0a05b67dd4c8c7da0ad3dbbf6dd | 0.575588 | 0.385837 | 0.189751 | correct | 0.153647 | 0.153344 | 0.000304 | correct |
| T3 | 348b2e07a2b1bc8551221a390f2fca24297af9300252e0775aaef576859747f6 | 0.871475 | 0.633410 | 0.238065 | correct | 0.193916 | 0.182773 | 0.011143 | correct |
| T5 | c6918dbc621761429d1807e3eed4441d874050a57397770b72b6774d12d9eb3f | 0.779993 | 0.762070 | 0.017923 | correct | 0.424389 | 0.409205 | 0.015184 | correct |
| T5 | 8ffcc0f6d555cdf4e4e34df8ef45a345661550777c109082fd1a834bc6f85a18 | 0.805632 | 0.724091 | 0.081542 | correct | 0.376612 | 0.376817 | -0.000204 | wrong |
