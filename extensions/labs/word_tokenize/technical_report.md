# Vietnamese Word Segmentation with underthesea

```
Author: Vu Anh
Date: July 27, 2023
```

Vietnamese Word Segmentation (VWS) plays a pivotal role in various Natural Language Processing (NLP) tasks for the Vietnamese language. Segmentation can be thought of as the process of splitting a sequence of characters into meaningful chunks or "words." This is particularly challenging for Vietnamese due to its nature of combining multiple lexical units into single written forms, which can be confusing without proper context.

Over the past years, numerous models have been proposed to tackle this issue, with Conditional Random Fields (CRF) being one of the prominent ones due to its ability to consider the context for making segmentation decisions. This report presents our experiment leveraging the CRF model for the VWS task on both the `UTS_WTK` and `VLSP2013_WTK` datasets.

## Methods

### Datasets

For our experiments, we utilized two datasets: `UTS_WTK` and `VLSP2013_WTK`.

Each of these datasets is meticulously tailored for Vietnamese Word Segmentation tasks, encompassing a vast range of textual domains. Their exhaustive scope guarantees a rigorous appraisal of our model's proficiency.

Employing both datasets ensures a comprehensive evaluation and robust validation of our methodology.

### Conditional Random Fields (CRF)

Conditional Random Fields (CRFs) are a type of statistical modeling method often used for structured prediction. Introduced by Lafferty et al. (2001), CRFs have found applications in various sequence labeling tasks.  For the Vietnamese Word Segmentation task, CRF models the sequence of labels (whether to split or not) given a sequence of input tokens. CRFs are advantageous for this task as they consider the entire sequence context when predicting for an individual token.

**Feature Engineering**

For our CRF model, we have leveraged various token-related features. Here's a comprehensive list of the features used

| Feature Type       | Features                                                                    |
| ----------------- | ---------------------------------------------------------------------------- |
| Unigram           | `T[-2]`, `T[-1]`, `T[0]`, `T[1]`, `T[2]`                                     |
| Bigram            | `T[-2,-1]`, `T[-1,0]`, `T[0,1]`, `T[1,2]`, `T[-2,0]`, `T[-1,1]`, `T[0,2]`    |
| Lowercase Unigram | `T[-2].lower`, `T[-1].lower`, `T[0].lower`, `T[1].lower`, `T[2].lower`       |
| Lowercase Bigram  | `T[-2,-1].lower`, `T[-1,0].lower`, `T[0,1].lower`, `T[1,2].lower`            |
| Is Digit          | `T[-1].isdigit`, `T[0].isdigit`, `T[1].isdigit`                              |
| Is Title          | `T[-2].istitle`, `T[-1].istitle`, `T[0].istitle`, `T[1].istitle`, `T[2].istitle`, `T[0,1].istitle`, `T[0,2].istitle`   |
| Is in Dictionary  | `T[-2].is_in_dict`, `T[-1].is_in_dict`, `T[0].is_in_dict`, `T[1].is_in_dict`, `T[2].is_in_dict`, `T[-2,-1].is_in_dict`, `T[-1,0].is_in_dict`, `T[0,1].is_in_dict`, `T[1,2].is_in_dict`, `T[-2,0].is_in_dict`, `T[-1,1].is_in_dict`, `T[0,2].is_in_dict` |

## Results

The table below captures the results of the Vietnamese Word Segmentation task using the Conditional Random Fields (CRF) model:

| Dataset         | Model      | F1 Score |
|:----------------|:-----------|---------:|
| UTS_WTK (1.0.0) | CRF        | 0.977    |
| VLSP2013_WTK    | CRF        | 0.973    |

## Conclusion

Our experiments using Conditional Random Fields for Vietnamese Word Segmentation on both the `UTS_WTK` and `VLSP2013_WTK` datasets have yielded promising results. The comprehensive feature engineering utilized effectively captures the intricate nuances of the Vietnamese language, as evidenced by the achieved F1 scores.

## Integration

Following the comprehensive training on the `VSLP2013_WTK` dataset, we secured a model checkpoint dated `20230727`. This refined model was subsequently integrated into the `underthesea` toolkit, specifically its version `6.6.0`.

### Checkpoint 20261225

The checkpoint `20261225` replaces `20230727`. It is trained with `train_uts_wtk.py` on the `large` train split of `UTS_WTK` (95,000 sentences), after correcting its labels: punctuation is never joined to a word, and "chàng trai" is one word ([#397](https://github.com/undertheseanlp/underthesea/issues/397)). It is also the first checkpoint to use the dictionary features: `CRFTrainer` used to extract features with an empty dictionary.

Word F1 on [UD Vietnamese-VTB](https://github.com/UniversalDependencies/UD_Vietnamese-VTB), which is not used for training:

| Checkpoint | dev    | test   |
|:-----------|-------:|-------:|
| 20230727   | 0.9554 | 0.9571 |
| 20261225   | 0.9645 | 0.9750 |

## References

```
@misc{UTS_WTK,
  title={UTS_WTK: a Vietnamese Word Segmentation Dataset},
  author={Vu Anh},
  year={2022}
}

@inproceedings{Lafferty2001ConditionalRF,
  title={Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data},
  author={John D. Lafferty and Andrew McCallum and Fernando Pereira},
  booktitle={International Conference on Machine Learning},
  year={2001}
}
```