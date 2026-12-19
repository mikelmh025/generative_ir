# GenIR: Generative Visual Feedback for Mental Image Retrieval

[![arXiv](https://img.shields.io/badge/arXiv-2506.06220-b31b1b.svg)](https://arxiv.org/abs/2506.06220)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://visual-generative-ir.github.io)
[![NeurIPS](https://img.shields.io/badge/NeurIPS-2025-blue.svg)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c87da7d6ba0fb37236df181db9c2b8ff-Abstract-Conference.html)

What if image search could show you what it understood? GenIR draws an image from your description. You can point out what looks wrong, refine the description and search again.

[![Four rounds of visual feedback for a giraffe query from Figure 7](https://mikelmh025.github.io/Minghao-web-page/assets/research/genir.png)](https://visual-generative-ir.github.io/)

[Replay three searches](https://mikelmh025.github.io/Minghao-web-page/labs/genir-explorer/) · [Check a download](#check-a-download) · [Run the experiments](#installation) · [Cite the paper](#citation)

The interactive replay uses three public dialogues and a separate 13-photo gallery. Its ResNet-18 rankings illustrate how a query evolves. See [Results](#results) for the full evaluation.

## Dataset

### MSCOCO Dataset
We use the MSCOCO 2017 Unlabeled images dataset (123K images, 19GB) for our experiments.
- Download from: [COCO Dataset](https://cocodataset.org/#download)
- After downloading, organize the dataset in the following structure:
  ```
  data/
  └── mscoco/
      └── unlabeled2017/
          └── [image files]
  ```
- The required JSON files for queries and corpus are provided in the `ChatIR` folder

### Synthetic visual feedback

The [GenIR dataset](https://huggingface.co/datasets/dyang39/GenIR) includes recorded dialogues and images. To inspect one sample before downloading the full snapshot, install `huggingface_hub` and run the following from the repository root.

```sh
python -m pip install huggingface_hub
```

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="dyang39/GenIR",
    repo_type="dataset",
    local_dir="./data/GenIR_dataset_MSCOCO",
    allow_patterns=["image_000000503420/*"],
)
```

Remove `allow_patterns` for the full dataset. The selected sample contains [the original photo, dialogue and generated images](https://huggingface.co/datasets/dyang39/GenIR/tree/main/image_000000503420). The model and evaluation scripts also need the COCO image collection above.

## Check a download

The checker runs with the Python standard library. Point it at the directory **containing** the `image_<id>` folders.

```sh
python check_rounds.py ./data/GenIR_dataset_MSCOCO --rounds 10
```

This checks that `image_<id>/generated_images/generated_0.jpg` through `generated_10.jpg` exist and are nonempty. Round 0 is the initial image. Every existing sample folder is checked, including those outside any supplied ID list.

To catch missing sample folders, pass a text file with one ID per line, preserving leading zeros. A JSON array of string IDs or a VisDial query array with `img` paths also works. Use the specific list you intended to download. A partial snapshot will generally omit other queries.

```sh
echo 000000503420 > expected.txt
python check_rounds.py ./data/GenIR_dataset_MSCOCO --expected-ids expected.txt --json
```

The JSON report lists missing sample directories in `missing_folders` and gaps in existing directories under `missing_rounds`. Counts of checked and incomplete folders exclude absent directories. Without an ID list, missing directories are undetectable.

| Exit | Meaning |
| --- | --- |
| 0 | All checked files are nonempty and all expected folders are present. |
| 1 | A folder or frame is missing, or a frame is empty. |
| 2 | Invalid arguments, unreadable input, missing root or no sample folders without an expected list. |

This check does not decode images, verify captions or inspect the separate flat image collection. Run `python -m unittest test_check_rounds` for offline regression tests.

## Installation

This repository implements our proposed GenIR framework for mental image retrieval using multi-round caption refinement. The framework leverages generative models to improve retrieval performance through iterative refinement of image captions. While we primarily use Stable Diffusion 3.5 (SD3.5) and Gemma-3-4B in our experiments due to their ease of weight sharing, the framework is flexible and supports other generative models.

### Clone & Submodule Setup

```bash
git clone https://github.com/mikelmh025/generative_ir.git
cd generative_ir
git submodule update --init --recursive
```

> **Note:** The Infinity submodule has additional dependencies. If you plan to use the Infinity model, also run:
> ```bash
> pip install -r Infinity/requirements.txt
> ```

### Requirements

```bash
pip install -r requirements.txt
```

## Usage

### Running Experiments

Run from the repository root. The examples assume the COCO directory layout above. The main pipeline defaults to CUDA devices 0 and 1 and requires access to the specified Gemma and Stable Diffusion weights. Use `--max_images 1 --refinement_rounds 1` for a short first pass with the main pipeline.

- **GenIR (Ours)**: Fake image feedback using generative models (default: SD3.5 and Gemma-3-4B)
  ```bash
  python genIR_CaptionImageRefinement.py --input_dir ./data/mscoco
  ```

- **Baseline 1**: Prediction feedback
  ```bash
  python genIR_CaptionRefinment_VIsualPredictionFeedBack.py --input_dir ./data/mscoco
  ```

- **Baseline 2**: Textual feedback
  ```bash
  python genIR_CaptionRefinment_TextOnly.py --input_dir ./data/mscoco
  ```

### Evaluation

The image evaluator reads the flat files `<id>_<round>.jpg` under `--fake_images_dir`. The main pipeline writes those files and the nested directories checked above. The single-sample download only includes the nested layout. For a full downloaded snapshot, verify its separate `generated_images/` directory before using it as `--fake_images_dir`.

- **GenIR image retrieval** with the main pipeline’s default output directory
  ```bash
  python ChatIR/eval_img.py --img_root ./data/mscoco --fake_images_dir ./results_genir/caption_refinement_output_infinity/generated_images
  ```

- **Text-only Baseline Evaluation**
  ```bash
  python ChatIR/eval_textonly.py --img_root ./data/mscoco
  ```
### Evaluation Protocol & Replicability


- **Test Set Size**: For each dataset ([MSCOCO](https://cocodataset.org/), [FFHQ](https://github.com/NVlabs/ffhq-dataset), [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/), and [Clothing-ADC](https://huggingface.co/datasets/mikelmh025/ClothingADC)), we randomly sample 2,000 images from their respective validation or test sets.
- **Search Space**: During evaluation, the retrieval system searches against the entire database of each dataset (e.g., evaluating against all 1M+ images for Clothing-ADC). This ensures a realistic and challenging large-scale retrieval scenario.
- **Compute-Efficient Replication**: Empirically, we observed that the Hits@K metrics stabilize after approximately **500 samples**, with no significant statistical changes thereafter. For those looking to replicate our framework or test follow-up methods with limited compute, a minimum of 500 samples is recommended.

## Results

GenIR demonstrates significant improvements over existing interactive retrieval methods in Mental Image Retrieval scenarios. Detailed experimental results and comparisons are available in our paper.

## Acknowledgments

This work builds upon several previous works:
- [ChatIR](https://github.com/levymsn/ChatIR) - For the base implementation and evaluation framework
- [BLIP](https://github.com/salesforce/BLIP) - For the vision-language model components
- [Infinity](https://github.com/FoundationVision/Infinity.git) - For the generative model implementations
- [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) - For the text-to-image generation capabilities

This is an academic research project. Feel free to use this code for research purposes.

## Contact

For questions or discussions, please contact:
- Diji Yang: dyang39@ucsc.edu
- Minghao Liu: mliu40@ucsc.edu

## Citation

If you find this work useful for your research, please cite:

```bibtex
@inproceedings{yang2025genir,
  title={GenIR: Generative Visual Feedback for Mental Image Retrieval},
  author={Yang, Diji and Liu, Minghao and Lo, Chung-Hsiang and Zhang, Yi and Davis, James},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```
