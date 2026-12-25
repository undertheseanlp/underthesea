# Vietnamese Word Segmentation: Annotation Guidelines

**Status: draft 0.1 (2026-12-25), not yet approved by the maintainers.** The choices that still need a decision are in [Open questions](#8-open-questions).

These guidelines say where word boundaries go when labelling Vietnamese text for `word_tokenize`. They start from the VLSP guideline [1], and depart from it only where stated.

## 1. What is a word here?

A word is the smallest unit that syntax can move, replace or modify as a whole. Syntax cannot reach inside it. VLSP and the Penn Chinese Treebank use the same definition [2, 5].

A word is **not** the same as a dictionary entry. A dictionary may list `đưa ra` or `ngôi nhà` because readers look them up, while the text still contains two words. Being in a dictionary is evidence for a word, never proof.

## 2. Format

One token per line, a tab, then the label. An empty line ends the sentence.

- `B-W`: first token of a word
- `I-W`: any other token of the same word

```
Sinh	B-W
viên	I-W
đi	B-W
học	B-W
bằng	B-W
xe	B-W
buýt	I-W
.	B-W
```

In the rest of this document, `_` joins the syllables of one word and a space separates words: `Sinh_viên đi học bằng xe_buýt .`

- Never change, correct, add or delete text. Label misspelled words as if they were spelled correctly.
- Do not change how the text was split into tokens. Report token errors instead.

## 3. How to decide

First understand the sentence: **the meaning in context decides**. The same syllables can be segmented differently:

| Text | Segmentation |
|---|---|
| Quần áo để trong tủ. | `Quần_áo để trong tủ .` (clothes in general) |
| Quần xanh, áo trắng. | `Quần xanh , áo trắng .` |
| Nhà cửa bề bộn quá. | `Nhà_cửa bề_bộn quá .` |
| Ở nhà cửa luôn mở. | `Ở nhà cửa luôn mở .` (at home, the door is always open) |

Then look for the construction in [section 4](#4-rules-by-construction). A rule there wins over the tests below. If no rule fits, apply these tests in order and stop at the first that answers. A and B are the two parts.

| | Test | Result | Example |
|---|---|---|---|
| T1 | Is A or B unable to stand alone as a word with this meaning? | join | `đen_đúa`, `dưa_hấu` |
| T2 | Is the meaning of AB not predictable from A and B? | join | `chân_vịt` (propeller), `đầu_bếp` |
| T3 | Can something be inserted between A and B, with the meaning kept? | split | `trả nợ`: trả hết nợ |
| T4 | Can A or B be replaced freely by words of the same type, with the rest of the meaning kept? | split | `mùa hè`: mùa xuân, mùa thu, mùa đông |
| T5 | Still unsure? | split, and log it | |

T5 prefers splitting because, in experiments on the VLSP treebank, splitting the disputed cases gave better segmentation and better machine translation than joining them [3].

Not valid as reasons to join: the expression is frequent, it translates to one English word, or it is in a dictionary.

## 4. Rules by construction

### 4.1 Coordinating compounds

**Join** two parts of equal rank that together name something general: `quần_áo`, `bàn_ghế`, `cha_mẹ`, `thầy_cô`, `ăn_uống`, `mua_bán`, `xăng_dầu`.

**Split** when each part refers to its own thing: `cả mẹ lẫn con`, `quần xanh , áo trắng`.

### 4.2 Reduplication

- **Join** reduplicated words: `long_lanh`, `nhè_nhẹ`, `đo_đỏ`, `sạch_sành_sanh`, `đủng_đa_đủng_đỉnh`.
- **Join** a repeated syllable that means "every" or "many": `người_người`, `ngày_ngày`, `nhà_nhà`.
- **Join** the pattern AABB: `đi_đi_lại_lại`, `quần_quần_áo_áo`.
- **Split** the pattern A–B–A–C, where a comma could go in the middle: `chạy ngược chạy xuôi`.

### 4.3 Classifier + noun

**Split** a classifier or unit noun from its noun: `ngôi nhà`, `con đường`, `chiếc xe`, `bức tranh`, `trận đấu`, `cuộc thi`, `câu hỏi`, `vụ án`, `một đứa trẻ`.

The classifier can change while the noun stays: ngôi nhà, căn nhà, tòa nhà.

**Join** only when the whole is no longer classifier + noun. Treat this list as closed, and extend it through the [decision log](#6-workflow): `cuộc_sống`, `con_người`, `con_gái`, `con_trai`, `chàng_trai`, `cô_gái`, `cậu_bé`, `cô_bé`, `em_bé`.

`chàng_trai` was decided in [#397](https://github.com/undertheseanlp/underthesea/issues/397). The other words for people follow it so that the group is treated alike.

### 4.4 Nouns made with `sự`, `việc`, `nỗi`, `niềm`, `cái`

**Split**: `sự phát_triển`, `việc xây_dựng`, `nỗi buồn`, `niềm vui`, `cái đẹp`.

**Join** the fixed nouns `sự_kiện`, `sự_việc`, `sự_thật`, and `việc_làm` when it means "job".

### 4.5 Noun + modifier

**Join** when the whole names a kind of thing, and the modifier does not simply describe it:

- plants, animals: `cá_heo`, `hoa_hồng`, `rau_má`
- devices, vehicles, places: `máy_bay`, `xe_đạp`, `máy_tính`, `sân_bay`, `trường_học`

**Split** when the modifier gives:

- the material: `bàn gỗ`, `nồi đồng`
- the owner, place or purpose, freely chosen: `phòng khách`, `phòng ngủ`, `giá bán`, `bờ biển`
- one value of an open series: `mùa đông`, `món ăn`, `bữa ăn`, `bạn thân`

**Longer expressions**: when a longer name is made of parts that are words already, and its meaning follows from them, split it into those words: `trường đại_học`, `bệnh_viện đa_khoa`, `xe cứu_thương`, `mạng xã_hội`, `điện_thoại di_động`, `cảnh_sát giao_thông`. (VLSP joins some of these, such as "xe cứu thương".)

### 4.6 Prefixes and suffixes

| Element | Rule | Examples |
|---|---|---|
| bất, vô, phi, siêu, tái, đa, bán, tiểu + X | join | `bất_hợp_pháp`, `vô_trách_nhiệm`, `tái_định_cư` |
| X + hóa, viên, trưởng, học, kiều | join | `hiện_đại_hóa`, `điều_tra_viên`, `xã_hội_học`, `Việt_kiều` |
| phó + title | join | `phó_chủ_tịch`, `phó_giám_đốc` |
| nhà + profession | join | `nhà_báo`, `nhà_khoa_học`, `nhà_đầu_tư` |
| người + verb or adjective | split | `người lao_động`, `người tiêu_dùng`, `người dùng` |
| nữ, nam + profession | split | `nữ diễn_viên`, `nữ ca_sĩ` |
| cựu, cố, nguyên + title | split | `cựu tổng_thống`, `nguyên chủ_tịch` |

The last row departs from VLSP, which joins it. These elements apply to the whole phrase that follows: in "nguyên chủ tịch tỉnh", `nguyên` covers "chủ tịch tỉnh".

### 4.7 Verb + something

| Construction | Rule | Examples |
|---|---|---|
| verb + direction (ra, vào, lên, xuống, lại, về, qua, đi) | split | `đưa ra`, `quay lại`, `vượt qua`, `trở về`, `xảy ra` |
| verb + result | split | `tìm thấy`, `nhìn thấy`, `làm rõ`, `đánh mất` |
| verb + object | split | `chụp ảnh`, `trả nợ`, `bán hàng`, `đọc sách`, `đi học` |
| the parts cannot be separated, or the meaning has changed | join | `cảm_thấy`, `trở_thành`, `trở_nên`, `kết_hôn`, `làm_việc`, `trả_lời` |

Check with T3: "tìm không thấy", "đưa vấn đề này ra" and "chụp mấy tấm ảnh" are natural, but "cảm không thấy" is not.

### 4.8 Function words and connectives

This group cannot be derived from the tests alone, so follow the lists.

- **Join**: `có_thể`, `không_thể`, `một_số`, `tất_cả`, `chúng_tôi`, `chúng_ta`, `bao_giờ`, `bao_nhiêu`, `tại_sao`, `vì_sao`, `thế_nào`, `làm_sao`, `bởi_vì`, `vì_vậy`, `do_đó`, `do_vậy`, `cho_nên`, `tuy_nhiên`, `mặc_dù`, `ngoài_ra`, `như_vậy`, `như_thế`
- **Split**: `trong khi`, `sau khi`, `trước khi`, `sau đó`, `cho biết`, `cho rằng`, `so với`, `kể từ`, `cùng với`, `ngay cả`, `nhất là`, `không phải`, `không chỉ`, `mà còn`, `như thế_nào`, `một nửa`
- **Split** `bên` or `phía` + position: `bên cạnh`, `bên trong`, `phía sau`
- `hơn nữa` depends on use: `Hơn_nữa , giá lại rẻ .` (moreover), but `cần nhiều hơn nữa` (even more)

### 4.9 Time

- **Join**: `hôm_nay`, `hôm_qua`, `ngày_mai`, `năm_ngoái`, `chủ_nhật`
- **Split**: `năm nay`, `hàng năm`, `hàng ngày`, `buổi sáng`, `cuối tuần`, `trước đây`, `gần đây`, `thứ hai`
- **Split** dates into their parts: `ngày 2 tháng 9 năm 1945`. A date such as `2/9/1945` stays one token.

### 4.10 Numbers and units

- **Join** a number written in words: `hai_mươi`, `ba_trăm`, `ba_phần_tư`.
- A number written in digits is one token: `1.500`, `3,5`.
- **Split** digits from a following word, and a number from its unit: `20 triệu đồng`, `hai_mươi tấn`.
- **Split** `%` from the number: `50 %`. (VLSP keeps "50%" as one unit. The training script of underthesea never joins a symbol to a word.)

### 4.11 Names

- **Join** the full name of a person or place, foreign names included: `Nguyễn_Thị_Minh_Khai`, `Hà_Nội`, `Hồ_Chí_Minh`, `Barack_Obama`, `New_York`.
- **Split** titles and general nouns from the name: `ông Nam`, `bác_sĩ Lan`, `tỉnh Nghệ_An`, `sông Hồng`, `thành_phố Hồ_Chí_Minh`.
- **Organizations**: segment as normal text, and join only the names inside: `Đại_học Quốc_gia Hà_Nội`, `Công_ty Cao_su Đồng_Nai`.
- Capital letters are a hint, not a rule: headlines and names of organizations capitalize ordinary words.

### 4.12 Foreign words, abbreviations, punctuation

- **Foreign words** that are not names: one word per space-separated token: `machine learning`.
- **Borrowed words written in Vietnamese syllables**: join: `cà_phê`, `xi_măng`, `ba_lô`.
- **Abbreviations**: one token, never joined to the next word: `TP HCM`, `UBND tỉnh`.
- **Punctuation and symbols** are always separate words, always `B-W`, and the token after them is always `B-W`.

### 4.13 Idioms and set phrases

- **Join** an idiom in its fixed form: `cao_chạy_xa_bay`, `nước_mất_nhà_tan`.
- **Split** an idiom that the author has changed or interrupted.
- **Split** longer set phrases used to organize a text: `nói tóm_lại`, `đáng chú_ý là`.

## 5. Common mistakes

| Wrong | Right | Why |
|---|---|---|
| `ngôi_nhà` | `ngôi nhà` | classifier (4.3) |
| `chàng trai_trẻ` | `chàng_trai trẻ` | the boundary is in the wrong place (4.3) |
| `trường_đại_học` | `trường đại_học` | made of words, meaning follows (4.5) |
| `như_thế_nào` | `như thế_nào` | listed (4.8) |
| `ông_Nam` | `ông Nam` | title (4.11) |
| `100_%` | `100 %` | symbol (4.10) |
| `phó chủ_tịch` | `phó_chủ_tịch` | prefix (4.6) |

## 6. Workflow

1. **Pilot**: two people label the same 200 sentences separately, without looking at the output of a model.
2. **Measure** agreement as word F1 between the two, and list every difference by rule number.
3. **Discuss** the differences, then fix the guidelines, not only the sentences.
4. **Repeat** until agreement is stable. The treebank of Nguyen reports agreement above 90% [4], which is a reasonable minimum.
5. **Annotate** the rest, with at least 10% labelled twice.
6. **Check consistency**: list every string that appears both joined and split, and review each one. Some are correct, such as `hơn nữa`; most are errors.

Keep a **decision log** with one line per unclear expression: the expression, a sentence, the decision, the rule, and the date. The same expression in the same meaning must always get the same label.

If you correct the output of a model instead of starting from raw text, say so in the dataset description. Annotators tend to accept what they are shown.

## 7. How this compares with existing data

Counts are **joined / split**, ignoring case. `UTS_WTK` is the `large` train split (95,000 sentences), before the corrections of the training script. Its labels were generated by an older `word_tokenize`, so they show what the model learned, not what people decided. UD Vietnamese-VTB has 3,323 sentences, from the VLSP treebank.

| Expression | UTS_WTK | UD-VTB | This draft |
|---|---:|---:|---|
| ngôi nhà | 0 / 249 | 0 / 16 | split |
| cuộc sống | 658 / 0 | 27 / 0 | join |
| đưa ra | 0 / 568 | 0 / 13 | split |
| sau khi | 0 / 1,387 | 0 / 26 | split |
| không thể | 1,051 / 1 | 49 / 0 | join |
| nhà khoa học | 219 / 0 | 1 / 4 | join |
| như vậy | 418 / 317 | 19 / 12 | join |
| bên cạnh | 272 / 236 | 0 / 3 | split |
| trở về | 169 / 81 | 12 / 11 | split |
| vụ án | 185 / 31 | 8 / 2 | **split (changes the data)** |
| cô gái | 5 / 433 | 4 / 35 | **join (changes the data)** |
| phó chủ tịch | 13 / 139 | 7 / 4 | **join (changes UTS_WTK)** |
| điện thoại di động | 48 / 0 | 10 / 1 | **split (changes the data)** |
| mà còn | 184 / 15 | 1 / 0 | **split (changes the data)** |

**The 2026 dictionary.** Of the 216 words added in version 2026.2.0, 215 appear at least 5 times in `UTS_WTK`. 146 of them are split more than 90% of the time, 18 are joined more than 90% of the time, and 51 are mixed. Adding a word to the dictionary must therefore not change its segmentation automatically.

## 8. Open questions

Each row has the choice made in this draft. A different answer changes only the section named.

| # | Question | This draft | Alternative |
|---|---|---|---|
| 1 | Words for people: cô gái, cậu bé, em bé (4.3) | join, like `chàng_trai` | split, as in both datasets |
| 2 | Long names made of words: xe cứu thương, điện thoại di động (4.5) | split | join, as VLSP does for "xe cứu thương" |
| 3 | phó + title (4.6) | join, as VLSP | split, as most of `UTS_WTK` |
| 4 | cựu, cố, nguyên + title (4.6) | split | join, as VLSP |
| 5 | nhà + profession (4.6) | join, as VLSP | split, as Nguyen [4] |
| 6 | Idioms (4.13) | join, as VLSP 2009 | split and mark the phrase, as VLSP 2022 [6] |
| 7 | Repeated pairs AABB: đi đi lại lại (4.2) | join, as VLSP | split, as Nguyen [4] when a comma or conjunction fits |
| 8 | xảy ra: "xảy" does not stand alone (4.7) | split, like other verbs with a direction | join, by test T1 |

## 9. Sources

1. Nguyễn Thị Minh Huyền, Hoàng Thị Tuyền Linh, Vũ Xuân Lương. [Hướng dẫn nhận diện đơn vị từ trong văn bản tiếng Việt](http://www.jaist.ac.jp/~bao/VLSP-text/Mar2009/SP82_%20Baocaokythuat_2009thang3.pdf). VLSP technical report SP8.2, 2009.
2. Phuong-Thai Nguyen et al. [Building a Large Syntactically-Annotated Corpus of Vietnamese](https://aclanthology.org/W09-3035/). Linguistic Annotation Workshop, 2009.
3. Quy T. Nguyen, Ngan L.T. Nguyen, Yusuke Miyao. [Comparing Different Criteria for Vietnamese Word Segmentation](https://aclanthology.org/W12-5005/). 2012.
4. Quy T. Nguyen. [Building a Treebank for Vietnamese Syntactic Parsing](https://ir.soken.ac.jp/record/5684/files/A1972%E6%9C%AC%E6%96%87.pdf), section 3.3.1. PhD thesis, SOKENDAI. See also [Challenges and Solutions for Consistent Annotation of Vietnamese Treebank](https://aclanthology.org/L16-1243/), LREC 2016.
5. Fei Xia. [The Segmentation Guidelines for the Penn Chinese Treebank (3.0)](https://repository.upenn.edu/handle/20.500.14332/37641). University of Pennsylvania, IRCS-00-06, 2000. Tests T1 to T4 are adapted from its section 1.2.
6. [Vietnamese POS tag guidelines for the VLSP 2022 parsing task](https://docs.google.com/document/d/1gDghiO7DkBALB04teCDvc0uoC7mPZLCU/).
7. Universal Dependencies: [Vietnamese](https://universaldependencies.org/vi/) and [Tokenization and Word Segmentation](https://universaldependencies.org/u/overview/tokenization.html).
8. Data: [UTS_WTK](https://huggingface.co/datasets/undertheseanlp/UTS_WTK) (Apache-2.0) and [UD Vietnamese-VTB](https://github.com/UniversalDependencies/UD_Vietnamese-VTB) (CC BY-SA 4.0).
