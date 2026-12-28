# The 2022 version

These are the first scripts and notebook of this project, kept unchanged for reference. They expect
the old folder layout and package versions, so they don't run as they are. The current code is in
`src/`.

Rerunning this model gives the 77% accuracy it reported on 200 test reviews. These were its problems:

| Problem | Effect | Now |
|---|---|---|
| Stop word removal deleted "not" | Opposite reviews became identical | The final recipe reads the raw text |
| TF-IDF was fitted on all reviews before the split | Test text leaked into the features. The effect was small: a clean fit scores 78% | Features are fitted inside each training fold |
| One split with 200 test reviews | The 95% margin is about 6 points either way | 50 train and test splits, with intervals |
| Confusion matrix labels were swapped | "Positive" and "Negative" were the wrong way round | Rebuilt from the predictions |
| 79% was described as training accuracy | It was the cross-validation score. Training accuracy was 95% | Only scores on unseen reviews are reported |
