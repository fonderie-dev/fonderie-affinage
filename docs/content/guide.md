---
title: "Guide"
description: "How to use Affinage: installation, run configuration, data preparation, training methods, run records and export. Outline; coming soon."
summary: "Fine-tuning a pinned base model on domain data and exporting the resulting local model."
lede: "The guide follows the preparation of a domain dataset, the fine-tuning of a pinned base model and the export of a customised local model. Each step is recorded."
outlineTitle: "Planned chapters"
outline:
  - id: installation
    title: "Installation"
    text: "Install a released version and add the optional training libraries only if they are required."
  - id: first-run
    title: "A first run"
    text: "Complete a CPU fine-tuning run with a tiny model and synthetic data. Configuration, training and export take a few minutes."
  - id: configuration
    title: "Run configuration"
    text: "Specify the base model and revision, data, method, hyperparameters and seeds in a version-controlled configuration file."
  - id: data
    title: "Preparing domain data"
    text: "Prepare the training input with a manifest and checksums. Document the train–test split so that [Essai](https://fonderie-dev.github.io/fonderie-essai/) can check for overlap."
  - id: methods
    title: "Training methods"
    text: "Compare the memory requirements and duration of full fine-tuning and parameter-efficient methods such as LoRA to select a suitable method."
  - id: run-record
    title: "The run record"
    text: "Examine the record written alongside each output in accordance with the [Fonderie run record](https://fonderie-dev.github.io/website/methode/#the-run-record)."
  - id: export
    title: "Export as a local model"
    text: "Select the appropriate output for local use from merged `safetensors` weights, an adapter or a quantised file for a local runtime."
  - id: model-card
    title: "The model card"
    text: "Identify the base model, data, run record, licence obligations and known limitations in the generated model card."
  - id: licences
    title: "Licences and restricted data"
    text: "Check the licences for the base model and data before training and again before release. See [licensing and memorisation](https://fonderie-dev.github.io/website/methode/#licensing-and-memorisation) for the reasons why weights trained on restricted data are withheld from publication."
---

## Available now: install from source

A release is not yet available. To install and test the current scaffold,
clone the repository and run the following commands.

```sh
git clone https://github.com/fonderie-dev/fonderie-affinage.git
cd fonderie-affinage
python -m pip install -e ".[dev]"
python -m pytest
```

The tests use tiny synthetic models and data. Neither a GPU nor additional
downloads are required.
