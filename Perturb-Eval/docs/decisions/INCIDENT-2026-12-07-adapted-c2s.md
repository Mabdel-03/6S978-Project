# INCIDENT 2026-12-07 — adapted C2S leakage check (HARD STOP)

Status: resolved 2026-12-07 — false positive of the L6 read check (no held-out row was read; see Resolution) ·
Decision: DR-024 · Both runs were 20-arm smoke builds into a scratch directory; no training had started.

## Profile G02 — 376 violation(s) (2026-12-07T04:24:35Z)

```json
{
 "n_dev_used": 128,
 "n_train": 20,
 "profile": "G02",
 "stage": "after cell reads (L6)"
}
```

- L6 control rows D02/K562_essential_raw_singlecell_01[304245:304248] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307561:307563] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308625:308627] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303935:303937] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304329:304331] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309295:309297] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309801:309803] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300098:300100] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300243:300246] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306679:306681] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302867:302869] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305174:305177] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299694:310385] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300218:300220] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303935:303938] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308704:308706] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309425:309428] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299694:310385] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299882:299884] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304471:304476] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307827:307829] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306236:306239] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306445:306447] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307758:307760] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309893:309895] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310158:310161] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304047:304049] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304937:304939] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306958:306962] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300243:300245] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300863:300865] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302216:302219] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304474:304476] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306679:306681] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306728:306730] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308441:308443] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309224:309226] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301331:301333] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302135:302137] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302275:302279] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306679:306681] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303810:303813] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305062:305064] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309667:309670] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305624:305626] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308283:308286] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302135:302137] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302216:302219] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303665:303667] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300218:300221] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305402:305404] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1938312:1938314] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1931419:1931421] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1971105:1971107] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1919177:1919179] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1918660:1918662] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1969201:1969203] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1932128:1932130] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1940704:1940706] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1971692:1971694] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1972233:1972235] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1974773:1974775] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1916327:1916329] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1980706:1980708] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1957255:1957257] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1971692:1971694] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1939864:1939866] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1934360:1934362] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1980424:1980426] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1937060:1937062] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1976066:1976068] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1989045:1989047] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1933639:1933641] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1927283:1927285] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1985315:1985318] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1962431:1962433] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1964650:1964652] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1914250:1989578] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1950462:1950465] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1952147:1952149] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1916829:1916831] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1919931:1919934] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1923980:1923982] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1925011:1925013] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1917779:1917781] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1943909:1943911] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1921476:1921478] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1926140:1926142] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1919842:1919844] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1936039:1936041] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1989144:1989146] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1976140:1976142] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1957132:1957134] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1948064:1948066] outside the context's control constructs
- L6 control rows D02/K562_gwps_raw_singlecell_01[1977007:1977009] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[237114:237117] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[237955:237957] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[240939:240941] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[241781:241783] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[246504:246506] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[247509:247511] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[244345:244348] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[245934:245938] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[238994:238997] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[241686:241688] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242228:242231] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[243087:243089] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[243334:243336] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[243882:243884] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[246174:246176] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[237955:237957] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[245773:245775] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[247681:247683] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[237644:237647] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[244273:244276] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[244844:244846] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[245773:245775] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[246633:246635] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[236623:236626] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242366:242368] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[243393:243395] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[241920:241922] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242644:242646] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[236892:236894] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[241301:241303] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[244843:244847] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[237176:237178] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[237788:237790] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[240628:240630] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[241781:241783] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242262:242267] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[236429:247914] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[239993:239995] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[240628:240633] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[243504:243507] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[247217:247222] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[236429:247914] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[237551:237554] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[238138:238141] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[238209:238213] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[247508:247511] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[240151:240153] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[244740:244742] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[243271:243273] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[240628:240630] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[240801:240803] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242137:242140] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[247217:247219] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[238994:238999] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242024:242029] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[245514:245518] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[245816:245818] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[238138:238141] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242835:242837] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[244346:244348] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[246633:246635] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[238025:238027] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[239993:239996] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[241345:241347] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242138:242140] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[243956:243959] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[247370:247373] outside the context's control constructs
- L6 control rows D02/rpe1_raw_singlecell_01[242026:242028] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[140962:140965] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[141264:141266] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[141349:141351] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[142775:142779] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[142866:142869] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[142913:142915] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[143400:143405] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[143675:143677] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[143761:143765] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[143852:143855] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[143886:143892] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[144393:144398] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[144707:144710] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[144835:144838] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[144876:144879] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[140497:145473] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[140610:140612] outside the context's control constructs
- L6 control rows D03/GSE264667_hepg2_raw_singlecell_01[140639:140641] outside the context's control constructs
- ... and 176 more

## Profile G00 — 1680 violation(s) (2026-12-07T04:24:53Z)

```json
{
 "n_dev_used": 128,
 "n_train": 20,
 "profile": "G00",
 "stage": "after cell reads (L6)"
}
```

- L6 control rows D02/K562_essential_raw_singlecell_01[302035:302038] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303286:303290] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303809:303813] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306359:306361] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309893:309895] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299882:299884] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300243:300245] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308803:308805] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310085:310087] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305536:305540] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305927:305929] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306057:306061] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307030:307032] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308704:308706] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309346:309348] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303665:303669] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307404:307407] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300000:300002] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300501:300503] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301000:301002] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301331:301333] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306130:306133] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306359:306361] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302950:302953] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303370:303373] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309800:309803] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304633:304635] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305175:305177] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307758:307761] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308441:308443] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304760:304762] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306236:306239] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306445:306449] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308441:308443] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306235:306239] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300098:300100] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301978:301980] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304633:304635] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305624:305626] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302951:302953] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305358:305361] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307758:307760] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308441:308443] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309020:309022] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310157:310161] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303935:303937] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304687:304689] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308704:308706] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310258:310261] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303810:303812] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305061:305064] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306524:306526] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308390:308395] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301665:301668] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302035:302037] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303061:303066] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308169:308171] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309667:309669] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310158:310160] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305790:305792] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309346:309348] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309667:309669] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301978:301980] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304047:304049] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307173:307175] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310259:310261] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300243:300246] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301978:301980] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305359:305361] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305401:305404] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310085:310087] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299881:299884] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305175:305177] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307405:307407] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304047:304049] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305402:305404] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305790:305792] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305927:305929] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308624:308628] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308169:308171] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310085:310087] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305402:305406] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300322:300324] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301144:301146] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301435:301437] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306059:306061] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309020:309022] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303866:303869] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305623:305627] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306727:306730] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307827:307829] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300863:300866] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303575:303578] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305790:305792] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307338:307341] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301331:301334] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305359:305361] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305402:305404] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307030:307032] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307456:307458] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302133:302137] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302951:302956] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304937:304939] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305062:305064] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306059:306061] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308284:308287] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301204:301206] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308803:308806] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310259:310262] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307827:307830] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300243:300245] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301144:301146] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301331:301333] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301665:301667] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304329:304331] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306237:306240] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306359:306361] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308625:308627] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300000:300002] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306727:306730] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300415:300417] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305359:305361] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306524:306527] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308441:308443] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301978:301980] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304474:304476] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305402:305405] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305789:305792] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306129:306133] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307992:307994] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308703:308706] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303368:303372] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308392:308395] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309112:309114] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302464:302466] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303665:303667] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306859:306863] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309295:309297] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306059:306063] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308041:308043] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308703:308706] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309801:309805] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300218:300221] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301978:301981] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310084:310087] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305925:305929] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309295:309297] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301331:301333] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302623:302625] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303809:303812] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305624:305627] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307030:307032] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[310085:310088] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303809:303812] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308803:308805] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299752:299757] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302710:302712] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302951:302953] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303810:303812] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304245:304247] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305536:305538] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305790:305792] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309295:309298] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309422:309428] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309801:309803] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301978:301980] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309800:309803] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299882:299884] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302035:302038] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302623:302625] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[308392:308394] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300098:300100] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[304474:304476] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309112:309114] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307030:307032] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309893:309895] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299882:299884] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[303864:303869] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299694:310385] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309426:309429] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[309801:309803] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299694:310385] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300000:300003] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307456:307458] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299694:310385] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300000:300002] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300242:300246] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305062:305064] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[305174:305178] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307561:307563] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299694:310385] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300000:300002] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301330:301333] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[306058:306062] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[307758:307760] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[299694:310385] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[300218:300220] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301665:301667] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[301978:301981] outside the context's control constructs
- L6 control rows D02/K562_essential_raw_singlecell_01[302277:302279] outside the context's control constructs
- ... and 1480 more

## Resolution (2026-12-07)

**What fired.** Every violation in both smoke runs was of one kind: "control rows outside the context's control
constructs". No violation was "overlap a held-out condition" and none was "treated rows outside every selected arm".

**Cause: a bug in the checker, not a leak.**
- The read ledger compressed each draw's control-cell rows into contiguous runs.
- L6 then required each run to lie inside ONE control construct's row range.
- Control constructs (non-targeting guides; vehicle wells) are stored back to back. A run that crossed the boundary
  between two adjacent control constructs (e.g. `[304245:304248]`, or `[140497:145473]` for a full-pool sanity read)
  was therefore flagged, although every row in it is a control row of the arm's own context.

**Fix (`training/leakage.py`, `training/build_data.py`).**
- L6 now tests containment against the union of the context's control-construct ranges (adjacent ranges merged),
  and the union of the selected arms' ranges for treated reads. The held-out-overlap test is unchanged.
- The ledger now records what is actually read from disk:
  - every control-construct range of the context (`ContextControls` loads all of them once);
  - each selected arm's range.
- Per-draw subsets of the in-memory control matrix are no longer logged as separate reads.
- Unit test `test_read_check_catches_held_out_and_stray_reads` now includes the adjacent-construct case (accepted)
  and a gap case (rejected).

**Evidence.** Both smoke builds were re-assembled from the SAME shards (the same per-draw read ledgers that raised
376 + 1,680 violations) with the fixed check:
- G02: 0 violations;
- G00: 0 violations, including the unchanged held-out-overlap test over every recorded read.

The public control-asset identity check also passed for every context. Training proceeded only on data whose
`leakage_check.json` passed.
