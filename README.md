# Small enough: a farm camera that records only unfamiliar animals

CodeChef-VIT AI/ML Recruitment 2027, Task 2, by Aditya Sharma.

The model looks at one image. If it recognises a familiar animal, recording is skipped. If the animal is unfamiliar or the model is unsure, it records.

## Files
- `notebook.ipynb`: data preparation, training, curves and evaluation
- `final_model.pt`: final weights, class names and threshold
- `inference.py`: prediction for one image
- `AI_USE.md`: how AI tools were used

## Run inference
```
pip install torch torchvision pillow
python inference.py path/to/image.jpg
```
It prints the class (or `unfamiliar`), the confidence in the best familiar class, and `record` or `skip`. Run it from the repository folder.

To reproduce training, open `notebook.ipynb` in Google Colab (T4 GPU) and use Runtime → Run all. Small differences between GPU runs are possible.

## Data
- [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
- [Animal Image Dataset (90 animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals)

**Familiar classes (8):** butterfly, cat, chicken, cow, dog, elephant, horse, sheep.

Images with an identical perceptual hash were removed before splitting (1,070 in Animals-10, including the two reserved classes). Split: 70/15/15, stratified, seed 42.

| Set | Images |
|---|---|
| Familiar train / validation / test | 13,055 / 2,798 / 2,798 |
| Unfamiliar test A: spider, squirrel | 6,458 |
| Unfamiliar test B: deer, boar, fox, wolf, bear, goat, pig, leopard | 480 |
| Outlier training (59 other classes) | 3,540 |
| Outlier validation (15 other classes) | 900 |

## Models
- **Baseline:** four blocks of 3×3 convolution, ReLU and max pooling (16, 32, 64, 128 channels), global average pooling and one linear layer. Adam, learning rate 0.001, 15 epochs, batch size 64.
- **Final:** MobileNetV3-Small with ImageNet weights, classifier replaced by one linear layer. Adam, learning rate 0.0003, 10 epochs, flip and brightness augmentation, outlier exposure.

Outlier exposure adds a loss term (weight 0.5) that pushes predictions on other animals towards equal probability for all classes.

## Experiments (familiar validation set)
| Step | Accuracy | Macro F1 |
|---|---|---|
| Baseline | 0.625 | 0.594 |
| + batch normalisation | 0.678 | 0.657 |
| + augmentation | 0.657 | 0.635 |
| Pretrained MobileNetV3-Small | 0.895 | 0.890 |
| + outlier exposure | not recorded | about 0.87 |

The first two steps change one thing each. The MobileNet step also changes the learning rate and number of epochs. Augmentation did not improve the validation score (it was slightly lower). It was kept to add lighting variation, but its effect in dim light has not been tested.

The pretrained model without outlier exposure overfitted: training F1 was about 0.99, and validation loss rose after the early epochs.

## When to record
Record if the highest softmax probability is below the threshold. The threshold (0.4679) is the 5th percentile of confidence on familiar validation images, so 95% of those are skipped.

## Test results
| Measure | Baseline | Final |
|---|---|---|
| Accuracy | 0.631 | 0.878 |
| Macro F1 | 0.595 | 0.873 |
| Familiar recorded unnecessarily | 5.3% | 4.9% |
| Missed unfamiliar, test A | 87.8% | 29.5% |
| Missed unfamiliar, test B | 92.1% | 38.5% |

The pretrained model without outlier exposure reached accuracy 0.888 and macro F1 0.879, but missed 79.7% of test A and 71.9% of test B.

**Important:** outlier exposure was added after seeing that the pretrained model missed most of test A, so test A is not a fully untouched test for that decision. Test B was chosen afterwards and was not used for training, epoch selection or the threshold. The notebook was later rerun to fix a bug that evaluated the last epoch instead of the best one.

Missed per class in test B: deer 28%, boar 30%, fox 30%, leopard 30%, wolf 37%, bear 38%, pig 52%, goat 63%.

## Camera limits (final model)
| Measure | Value | Limit |
|---|---|---|
| Input | 128×128 | 128×128 |
| Parameters | 931,624 | 1,000,000 |
| Weights file | 3.67 MiB | 5 MiB |
| MACs (convolution and linear layers) | 18.2 million | 100 million |
| CPU time per image (Colab, model only) | 7.8 ms | not set |

The baseline has 98,472 parameters.

## Two mistakes
- **Unnecessary recording:** a butterfly was guessed as elephant with confidence 0.13. The grey background and unusual angle are a likely cause.
- **Missed animal:** a close-up of a leopard's face was guessed as cat with confidence 1.00. It shares many features with a cat's face.

These are the least confident familiar test image and the most confident image in test B.

## Limitations
- More than a third of test B is still missed, so this is not reliable enough for a real farm.
- Results vary between training runs: an earlier run missed 46.7% of test B.
- ImageNet pretraining includes many of the "unfamiliar" animals.
- Butterfly and elephant are unlikely farm visitors. Some images are illustrations or contain people.
- Duplicate removal only catches identical hashes, and the two datasets were not checked against each other.
- CPU time was measured on Colab, not on camera hardware.
