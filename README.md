<div align="center">

# Handwritten Digit Reader

**Reads a whole page of handwritten digits from one photo, using a convolutional neural network trained on MNIST.**

[![Live demo](https://img.shields.io/badge/demo-live-1f5fbf)](https://handwritten-digit-reader.vercel.app/)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00?logo=tensorflow&logoColor=white)
![MNIST test accuracy 99.40%](https://img.shields.io/badge/MNIST%20accuracy-99.40%25-1a7f37)

[Live demo](https://handwritten-digit-reader.vercel.app/) · [Training notebook](mnist_cnn.ipynb) · [Results](#results) · [Run it locally](#run-it-locally)

<img src="docs/photo-reader.png" width="640" alt="A lined page of handwritten digits, each boxed and labelled with the value the model read">

*A simulated photo made from MNIST test digits. The model read all 19 correctly.*

</div>

## The main finding

My first model scored 99.16% on the standard MNIST test. Then I moved each digit three pixels
right and down, and accuracy **fell to 41.59%**. The model had only ever seen centred digits.

Two changes fixed this:

1. **Training on varied digits.** Random shifts, rotations and zooms raised accuracy on shifted
   digits to **98.88%**.
2. **Preparing the input the way MNIST was made.** Each digit is cropped, resized and centred by
   its centre of mass before the model sees it.

| Test | Original | Improved |
|---|---|---|
| Normal MNIST digits | 99.16% | 99.40% |
| Rotated 15° | 97.83% | 99.03% |
| Shifted 3 pixels | 41.59% | 98.88% |

![Accuracy of both models on unchanged, rotated and shifted digits](docs/robustness.png)

## Features

- **Photo reader:** finds every digit on a page, groups them into numbers and lines, and marks
  uncertain ones in orange.
- **Drawing pad:** draw a digit and compare the original and improved models.
- **Two versions:** a Streamlit app to run locally, and a website that runs the same models
  without TensorFlow.

## How a photo is read

1. Even out shadows and separate the ink from the paper.
2. Remove ruled lines and find each digit, joining broken strokes and splitting touching digits.
3. Turn each digit into a centred 28×28 image, as in MNIST.
4. Classify every digit with the CNN.
5. Group the digits into numbers and lines.

The steps are in [`photo.py`](photo.py), using NumPy, SciPy and Pillow.

## The models

Both are small convolutional networks, trained on 54,000 MNIST images with 6,000 held out for
validation. The 10,000 test images were only used to report results.

| | Original | Improved |
|---|---|---|
| Convolution layers | 3 | 3, with batch normalisation |
| Parameters | 93,322 | 459,050 |
| Data augmentation | None | Random rotation, shift and zoom |
| Dropout | None | 0.4 |
| Training | 5 epochs | Up to 25 epochs, with early stopping and learning-rate reduction |

## Results

| Test | Result |
|---|---|
| MNIST test set (10,000 images) | 99.40% |
| Digits in simulated photos (175 photos, about 20 digits each) | 98.7% |
| Simulated photos read with no mistakes | 77% |
| Simulated photos on ruled paper, the hardest case | 97.6% of digits |

The simulated photos place MNIST test digits on a page with shadows, tilt, blur, noise, ruled
lines and thin pens.

The website runs the network in plain NumPy, because TensorFlow is too large for Vercel.
Its predictions match TensorFlow's on all 10,000 test images.

## Limitations

- **Real photos may score lower.** I have not yet measured accuracy on real handwriting.
- The shift and rotation tests resemble the changes used in training, so they are not proof
  of accuracy on real handwriting either.
- It only knows digits, so it reads letters and symbols as digits too.
- It can be confident and wrong. These are the improved model's most confident mistakes:

![Twelve digits the improved model misread with high confidence](docs/mistakes.png)

## Run it locally

Needs Python 3.11 or newer.

```bash
git clone https://github.com/pardripp/handwritten-digit-reader.git
cd handwritten-digit-reader
pip install -r requirements.txt
streamlit run app.py
```

On Windows, you can double-click `run_app.bat` instead. It sets everything up the first time.

For the best results, use a dark pen, leave a small gap between digits, and fill the picture
with the page. To use the live camera on a phone, open the website, because browsers only
allow it over HTTPS.

## Project structure

```
├── mnist_cnn.ipynb     Training, evaluation and error analysis
├── app.py              Streamlit app
├── photo.py            Finds and reads the digits in a photo
├── preprocessing.py    Turns a drawing or digit into a 28x28 image
├── drawing_pad.py      Drawing pad component
├── export_web.py       Copies the reader and models into web/
├── models/             The two trained Keras models
├── docs/               Images for this page
└── web/                Website version for Vercel
```

After changing `photo.py`, `preprocessing.py` or the models, update and deploy the website:

```bash
python export_web.py
cd web
npx vercel --prod
```

## Built with

Python, TensorFlow/Keras, NumPy, SciPy, Pillow, scikit-learn, Streamlit and Vercel.

## License

[MIT](LICENSE)
